"""Assemble the browser version: page, wheel and example files in one folder.

    python web/build.py web/dist

Serve the folder over HTTP (for example ``python -m http.server -d web/dist``) and open
it on localhost or over HTTPS. A web worker loads a pinned Pyodide release from jsDelivr,
checks its loader against a SHA-384 hash, then installs this package from the bundled
wheel. The wheel is built with pip, or with ``uv build`` or ``python -m build`` when the
interpreter has no pip.
"""

import argparse
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "slice_finder"
SEARCH = ROOT / "docs" / "assets" / "search-example"


def build_wheel(output: Path) -> None:
    """Build the wheel with pip, or with uv or the build package when pip is missing."""
    if importlib.util.find_spec("pip"):
        command = [sys.executable, "-m", "pip", "wheel", "--no-deps", "-q", "-w", str(output)]
    elif shutil.which("uv"):
        command = ["uv", "build", "--wheel", "-q", "-o", str(output)]
    elif importlib.util.find_spec("build"):
        command = [sys.executable, "-m", "build", "--wheel", "-o", str(output)]
    else:
        raise SystemExit("Building the wheel needs pip, uv or the build package; install one.")
    subprocess.run([*command, str(ROOT)], check=True)


def build(output: Path) -> None:
    if output.exists():
        shutil.rmtree(output)
    (output / "example").mkdir(parents=True)
    build_wheel(output)
    (output / ".gitignore").unlink(missing_ok=True)  # written by uv build
    wheels = list(output.glob("prediction_diff-*.whl"))
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    if len(wheels) != 1 or f'const WHEEL = "{wheels[0].name}";' not in page:
        raise SystemExit("web/index.html WHEEL constant does not match the built wheel")
    (output / "index.html").write_text(page, encoding="utf-8")
    shutil.copyfile(ROOT / "web" / "worker.js", output / "worker.js")
    for name in ("policy.json", "predictions.csv", "metadata.csv"):
        shutil.copyfile(EXAMPLE / name, output / "example" / name)
    for source, name in (
        ("short-index/outcomes.csv", "search-outcomes.csv"),
        ("metadata.csv", "search-metadata.csv"),
    ):
        shutil.copyfile(SEARCH / source, output / "example" / name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
