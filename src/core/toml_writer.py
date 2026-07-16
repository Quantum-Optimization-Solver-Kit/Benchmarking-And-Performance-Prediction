"""Write a resolved config back out as TOML.

We can not use `tomllib` because it reads but does not write.

Handles only what the config schema uses: strings, numbers, bools, tables and
arrays of tables. TODO: maybe use TOML writer adapted for configs?
"""

from __future__ import annotations

from typing import Any


def _format_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if isinstance(value, list):
        return "[" + ", ".join(_format_scalar(item) for item in value) + "]"
    raise TypeError(f"cannot write {type(value).__name__} to TOML: {value!r}")


def _format_table(table: dict[str, Any]) -> list[str]:
    return [
        f"{key} = {_format_scalar(value)}"
        for key, value in table.items()
        if not isinstance(value, dict) and not _is_table_array(value)
    ]


def _is_table_array(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(i, dict) for i in value)


def dump_toml(document: dict[str, Any]) -> str:
    """Serialize a resolved config document.

    Top-level scalars come first, then tables, then arrays of tables.
    """
    lines: list[str] = []

    top_level = _format_table(document)
    if top_level:
        lines.extend(top_level)
        lines.append("")

    for key, value in document.items():
        if isinstance(value, dict):
            lines.append(f"[{key}]")
            lines.extend(_format_table(value))
            lines.append("")
        elif _is_table_array(value):
            for element in value:
                lines.append(f"[[{key}]]")
                lines.extend(_format_table(element))
                lines.append("")

    return "\n".join(lines).rstrip("\n") + "\n"
