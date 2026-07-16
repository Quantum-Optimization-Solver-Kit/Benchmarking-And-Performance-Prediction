"""The MIPfeature binary: the wrapper between Python and C++.
Computes the MIP descriptors of Hutter et al: https://www.sciencedirect.com/science/article/pii/S0004370213001082O
"""

from __future__ import annotations

import csv
import gzip
import re
import shutil
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path

from core.features import ExtractionFailure, ExtractorSpec, FailureReason
from core.registry import EXTRACTORS

# The binary prints two header/value pairs, structural first, timing second:
#
#     probtype, n_vars, n_constr, ...
#     1, 2025, 230, ...
#
#     time_relax, time_VCG0, ...
#     0.02, 0, ...
STRUCTURAL_HEADER_PREFIX = "probtype"
TIMING_HEADER_PREFIX = "time_relax"

# What the binary prints for a feature it could not compute. Kept as-is in the raw
# CSV and declared as `missing_sentinel`, so the ML stage converts it.
MISSING_VALUE_SENTINEL = -512.0

# MIPfeature and CPLEX both infer the file format from the extension, so a name the
# reader does not recognise fails deep inside it rather than here. Instances may
# additionally be gzipped.
SUPPORTED_INSTANCE_SUFFIXES = frozenset({".lp", ".mps", ".sav"})

DEFAULT_BINARY = Path("tools/MIPfeature")


def parse_feature_output(stdout: str, instance_name: str) -> dict[str, str]:
    """Turn MIPfeature's stdout into one instance's feature row.

    Locates the two blocks by header prefix rather than line number, because the
    binary emits stray text on some error paths.
    """
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]

    def index_of_header(prefix: str) -> int:
        for position, line in enumerate(lines):
            if line.startswith(prefix):
                return position
        raise ValueError(f"no header line starting with {prefix!r} in MIPfeature output")

    row: dict[str, str] = {"instance": instance_name}

    for prefix in (STRUCTURAL_HEADER_PREFIX, TIMING_HEADER_PREFIX):
        header_index = index_of_header(prefix)
        if header_index + 1 >= len(lines):
            raise ValueError(f"header {prefix!r} has no value line beneath it")

        names = [field.strip() for field in next(csv.reader([lines[header_index]]))]
        values = [field.strip() for field in next(csv.reader([lines[header_index + 1]]))]

        if len(names) != len(values):
            raise ValueError(
                f"{prefix!r} block has {len(names)} names but {len(values)} values"
            )
        row.update(zip(names, values))

    return row


def cplex_version() -> str | None:
    """The CPLEX on PATH.

    About 30 features are read out of CPLEX's log text, so they are coupled to a
    specific version. All -512 in those columns after an upgrade is that coupling
    breaking.
    """
    try:
        completed = subprocess.run(
            ["cplex", "-c", "quit"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    # The CLI announces begins with
    #   "Welcome to IBM(R) ILOG(R) CPLEX(R) Interactive Optimizer 22.1.1.0"
    for line in completed.stdout.splitlines():
        match = re.search(r"Interactive Optimizer\s+([\d.]+)", line)
        if match:
            return match.group(1)
    return None


@EXTRACTORS.register("mip_hutter")
class MipHutterExtractor:
    """The Hutter et al. MIP descriptors, via the MIPfeature binary."""

    name = "mip_hutter"
    problem_types = frozenset({"mip"})
    missing_sentinel = MISSING_VALUE_SENTINEL
    # probtype is a category code, not a magnitude. Declaring it here is what lets
    # the ML stage one-hot it.
    categorical_columns = frozenset({"probtype"})

    def __init__(
        self,
        probe_time_limit_sec: float = 5.0,
        timeout_sec: float = 120.0,
        binary: str | Path = DEFAULT_BINARY,
    ) -> None:
        # Defines what `mipgap`, `nodecnt` and `cplex_prob_time` mean: they measure
        # how far this machine got in these seconds, so they differ between runs and
        # must not vary between runs being compared.
        self.probe_time_limit_sec = float(probe_time_limit_sec)
        self.timeout_sec = float(timeout_sec)
        # The binary runs from a throwaway directory, so a relative path would not
        # survive the move.
        self.binary = Path(binary).resolve()

    def precheck(self) -> None:
        if not self.binary.is_file():
            raise FileNotFoundError(
                f"MIPfeature binary not found at {self.binary}.\n"
                f"  It is compiled during 'make build'; see vendor/README.md."
            )

    def parameters(self) -> dict[str, object]:
        """What inference needs to rebuild this extractor.
        """
        return {
            "probe_time_limit_sec": self.probe_time_limit_sec,
            "timeout_sec": self.timeout_sec,
        }

    def describe_version(self) -> dict[str, str]:
        version: dict[str, str] = {}
        if self.binary.is_file():
            version["binary_sha256"] = sha256(self.binary.read_bytes()).hexdigest()
        cplex = cplex_version()
        if cplex:
            version["cplex_version"] = cplex
        return version

    def spec(self) -> ExtractorSpec:
        return ExtractorSpec(
            name=self.name,
            missing_sentinel=self.missing_sentinel,
            categorical_columns=self.categorical_columns,
        )

    def _run_binary(
        self, instance_path: Path, working_directory: Path
    ) -> subprocess.CompletedProcess[str]:
        # CPLEX writes cplex.log and clone*.log into the current directory.
        return subprocess.run(
            [str(self.binary), str(instance_path), str(self.probe_time_limit_sec)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=self.timeout_sec,
            check=True,
            cwd=working_directory,
        )

    def _convert_to_lp(self, instance_path: Path, working_directory: Path) -> Path:
        """Rewrite an .mps as an .lp with CPLEX.

        Some instances crash MIPfeature as MPS but read fine as LP. Uses CPLEX
        because it is the same reader the binary uses.

        """
        lp_path = instance_path.with_suffix(".lp")
        completed = subprocess.run(
            ["cplex", "-c", f"read {instance_path}", f"write {lp_path}", "quit"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=self.timeout_sec,
            check=False,
            cwd=working_directory,
        )
        if completed.returncode != 0 or not lp_path.is_file():
            raise RuntimeError("CPLEX could not rewrite the instance as LP")
        return lp_path

    @staticmethod
    def _stage_instance(instance_path: Path, working_directory: Path) -> Path:
        """Copy the instance into `working_directory`, unzipping if needed.
        """
        if instance_path.suffix == ".gz":
            staged_path = working_directory / instance_path.name.removesuffix(".gz")
            with gzip.open(instance_path, "rb") as archive, staged_path.open("wb") as expanded:
                shutil.copyfileobj(archive, expanded)
        else:
            staged_path = working_directory / instance_path.name
            shutil.copyfile(instance_path, staged_path)

        if staged_path.suffix not in SUPPORTED_INSTANCE_SUFFIXES:
            raise ValueError(
                f"unsupported instance format '{staged_path.suffix}'; expected one of "
                f"{', '.join(sorted(SUPPORTED_INSTANCE_SUFFIXES))} (optionally gzipped)"
            )
        return staged_path

    def extract(self, instance_path: Path) -> dict[str, str] | ExtractionFailure:
        """The feature row for one instance: .lp, .mps or .sav, gzipped or not.
        """
        instance_name = instance_path.name

        with tempfile.TemporaryDirectory() as temporary_directory:
            working_directory = Path(temporary_directory)

            try:
                staged_path = self._stage_instance(instance_path, working_directory)
            except ValueError as format_error:
                return ExtractionFailure(
                    instance_name, FailureReason.UNSUPPORTED_FORMAT, str(format_error)
                )
            except (OSError, EOFError) as staging_error:
                return ExtractionFailure(
                    instance_name,
                    FailureReason.CONVERSION_FAILED,
                    f"could not read the instance: {staging_error}",
                )

            try:
                completed = self._run_binary(staged_path, working_directory)
            except subprocess.TimeoutExpired:
                return ExtractionFailure(
                    instance_name,
                    FailureReason.TIMEOUT,
                    f"exceeded {self.timeout_sec:g}s",
                )
            except subprocess.CalledProcessError as first_error:
                if staged_path.suffix == ".lp":
                    return ExtractionFailure(
                        instance_name,
                        FailureReason.BINARY_FAILED,
                        f"failed as LP (rc={first_error.returncode})",
                    )
                try:
                    lp_path = self._convert_to_lp(staged_path, working_directory)
                    completed = self._run_binary(lp_path, working_directory)
                except subprocess.TimeoutExpired:
                    return ExtractionFailure(
                        instance_name, FailureReason.TIMEOUT, "timed out on the LP retry"
                    )
                except RuntimeError as conversion_error:
                    return ExtractionFailure(
                        instance_name,
                        FailureReason.CONVERSION_FAILED,
                        f"MPS run failed (rc={first_error.returncode}); {conversion_error}",
                    )
                except subprocess.CalledProcessError as lp_error:
                    return ExtractionFailure(
                        instance_name,
                        FailureReason.BINARY_FAILED,
                        f"failed as MPS (rc={first_error.returncode}) "
                        f"and as LP (rc={lp_error.returncode})",
                    )

            try:
                return parse_feature_output(completed.stdout, instance_name)
            except ValueError as parse_error:
                return ExtractionFailure(
                    instance_name, FailureReason.PARSE_ERROR, str(parse_error)
                )
