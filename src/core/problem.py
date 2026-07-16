"""What kind of problem an instance is.

Plugins declare which types they handle, and `core.config` checks they agree
before a run starts. A solver cannot tell a QUBO from a MIP by its file path.
"""

from __future__ import annotations

# The vocabulary.
KNOWN_PROBLEM_TYPES: frozenset[str] = frozenset(
    {
        "mip",
        # The toy reference type.
        "toy",
        # unimplemented.
        #"qubo",
    }
)


def validate_problem_type(problem_type: str) -> str:
    """Return the problem type, or say what was expected instead."""
    if problem_type not in KNOWN_PROBLEM_TYPES:
        raise ValueError(
            f"unknown problem type {problem_type!r}; known types are "
            f"{', '.join(sorted(KNOWN_PROBLEM_TYPES))}"
        )
    return problem_type
