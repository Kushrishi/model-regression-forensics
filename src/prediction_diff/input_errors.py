"""Plain error messages for problems with input files.

Each message names the file, says what was found and what was expected, and is
printed without a usage block or a traceback. The checks here never accept or
reject anything the comparison itself would not; they only explain the problem.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

from pydantic import ValidationError

EXIT_INPUT_ERROR = 2


class InputError(ValueError):
    """A problem with one input, named by ``source`` (usually its path)."""

    def __init__(self, source: str | Path, message: str) -> None:
        self.source = str(source)
        self.message = message
        super().__init__(f"{self.source}: {message}")


def sample(values: Iterable[str], limit: int = 5) -> str:
    """A short, sorted list of IDs for a message."""
    items = sorted(values)
    shown = ", ".join(repr(item) for item in items[:limit])
    return shown + (f" and {len(items) - limit} more" if len(items) > limit else "")


def describe(error: BaseException) -> str:
    """One readable line for a parsing or validation error."""
    if isinstance(error, InputError):
        return error.message
    if isinstance(error, ValidationError):
        first, count = error.errors()[0], error.error_count()
        where = ".".join(str(part) for part in first.get("loc", ()))
        text = str(first.get("msg", "")).removeprefix("Value error, ")
        more = f" (and {count - 1} more problem{'s' if count > 2 else ''})" if count > 1 else ""
        return (f"{where}: {text}" if where else text) + more
    if isinstance(error, json.JSONDecodeError):
        return f"not valid JSON (line {error.lineno}, column {error.colno}: {error.msg})"
    if isinstance(error, UnicodeDecodeError):
        return "not UTF-8 text"
    if isinstance(error, KeyError):
        return f"missing field {error.args[0]!r}" if error.args else "missing field"
    return str(error)


def within[T](source: str | Path, parse: Callable[..., T], *args: object, **kwargs: object) -> T:
    """Run ``parse`` and name ``source`` in any error it raises."""
    try:
        return parse(*args, **kwargs)
    except InputError:
        raise
    except (ValueError, KeyError, TypeError) as error:
        raise InputError(source, describe(error)) from error


def read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except FileNotFoundError as error:
        raise InputError(path, "file not found") from error
    except IsADirectoryError as error:
        raise InputError(path, "is a folder; expected a file") from error
    except PermissionError as error:
        raise InputError(path, "permission denied") from error


def load_json(content: bytes, source: str | Path) -> object:
    """Parse JSON, with a hint when a CSV was given in its place."""
    try:
        return json.loads(content)
    except UnicodeDecodeError as error:
        raise InputError(source, "not UTF-8 text") from error
    except json.JSONDecodeError as error:
        head = content.lstrip()[:200].decode("utf-8", "replace").splitlines()
        hint = ""
        if head and "," in head[0] and not head[0].startswith(("{", "[")):
            hint = (
                f"; this looks like a CSV file (first line: {head[0][:80]!r}). "
                "The policy JSON comes first, then the predictions CSV"
            )
        raise InputError(source, describe(error) + hint) from error


def expected_labels(policy: object, source: str | Path) -> dict[str, str]:
    """Case ID to expected label from a policy, with a named error if it is malformed."""
    cases = policy.get("cases") if isinstance(policy, dict) else None
    if not isinstance(cases, list) or not all(
        isinstance(case, dict) and "case_id" in case and "expected" in case for case in cases
    ):
        raise InputError(
            source, 'expected a JSON object with "cases": [{"case_id": ..., "expected": ...}]'
        )
    return {case["case_id"]: case["expected"] for case in cases}


def check_case_ids(
    expected: Iterable[str], releases: Mapping[str, Iterable[str]], source: str | Path
) -> None:
    """Every release must predict exactly the policy's cases; name any that differ."""
    wanted = set(expected)
    for name, ids in releases.items():
        found = set(ids)
        if found == wanted:
            continue
        parts = []
        if missing := wanted - found:
            parts.append(f"no prediction for {len(missing)} policy case(s): {sample(missing)}")
        if extra := found - wanted:
            parts.append(f"{len(extra)} case ID(s) not in the policy: {sample(extra)}")
        raise InputError(source, f"release {name!r} has " + "; ".join(parts))


def check_slice_ids(policy: object, source: str | Path) -> None:
    """Name the unknown case IDs in any slice, when the policy has the usual shape."""
    if not isinstance(policy, dict):
        return
    known = {case.get("case_id") for case in policy.get("cases", []) if isinstance(case, dict)}
    for item in policy.get("slices", []) if isinstance(policy.get("slices"), list) else []:
        ids = item.get("case_ids") if isinstance(item, dict) else None
        if isinstance(ids, list) and all(isinstance(key, str) for key in ids):
            if unknown := set(ids) - known:
                raise InputError(
                    source,
                    f"slice {item.get('name')!r} lists {len(unknown)} case ID(s) that are not "
                    f"in cases: {sample(unknown)}",
                )


def load_labels(
    policy_path: Path, predictions_path: Path, candidate: str
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Expected, baseline and candidate labels by case ID, for the group searches."""
    from prediction_diff.prediction_sources import parse_prediction_csv

    policy = load_json(read_bytes(policy_path), policy_path)
    expected = expected_labels(policy, policy_path)
    releases = within(predictions_path, parse_prediction_csv, read_bytes(predictions_path))
    if candidate not in releases:
        raise InputError(
            predictions_path,
            f"no release named {candidate!r}; found releases: {', '.join(sorted(releases))}",
        )
    labels = {
        name: {p.case_id: p.observed for p in releases[name].predictions}
        for name in ("baseline", candidate)
    }
    check_case_ids(expected, labels, predictions_path)
    return expected, labels["baseline"], labels[candidate]


def report(command: str, error: BaseException) -> int:
    """Print one error line for ``command`` and return the input-error exit status."""
    text = str(error) if isinstance(error, InputError) else describe(error)
    if (
        isinstance(error, OSError)
        and error.filename is not None
        and not text.startswith(str(error.filename))
    ):
        text = f"{error.filename}: {error.strerror or text}"
    print(f"prediction-diff {command}: error: {text}", file=sys.stderr)
    return EXIT_INPUT_ERROR
