"""Assemble the browser version: page, wheel and example files in one folder.

    python web/build.py web/dist

Serve the folder over HTTP (for example ``python -m http.server -d web/dist``). The
page loads Pyodide from jsDelivr, then installs this package from the bundled wheel.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "slice_finder"
SEARCH = ROOT / "docs" / "assets" / "search-example"


def build(output: Path) -> None:
    if output.exists():
        shutil.rmtree(output)
    (output / "example").mkdir(parents=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-deps", "-q", "-w", str(output), str(ROOT)],
        check=True,
    )
    wheels = list(output.glob("model_regression_forensics-*.whl"))
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    if len(wheels) != 1 or f'const WHEEL = "{wheels[0].name}";' not in page:
        raise SystemExit("web/index.html WHEEL constant does not match the built wheel")
    (output / "index.html").write_text(page, encoding="utf-8")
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
