"""The legacy digits example must not replace retained evidence on rerun."""

import builtins
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "examples/digits_release_task.py"


def example_module():
    spec = importlib.util.spec_from_file_location("digits_example_output", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("kind", ["directory", "file", "dangling_symlink", "directory_symlink"])
def test_existing_output_is_preserved_before_scientific_imports(tmp_path, monkeypatch, kind):
    module = example_module()
    output = tmp_path / "attempt"
    sentinel = b"retained evidence\n"
    if kind == "directory":
        output.mkdir()
        (output / "input.json").write_bytes(sentinel)
    elif kind == "file":
        output.write_bytes(sentinel)
    elif kind == "dangling_symlink":
        output.symlink_to(tmp_path / "missing")
    else:
        target = tmp_path / "retained"
        target.mkdir()
        (target / "input.json").write_bytes(sentinel)
        output.symlink_to(target, target_is_directory=True)

    original_import = builtins.__import__

    def guard(name, *args, **kwargs):
        if name.split(".")[0] in {"numpy", "sklearn"}:
            raise AssertionError("existing output reached the scientific dependency boundary")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guard)
    with pytest.raises(FileExistsError):
        module.run(output)
    if kind in {"directory", "directory_symlink"}:
        assert (output / "input.json").read_bytes() == sentinel
        assert list(output.iterdir()) == [output / "input.json"]
    elif kind == "file":
        assert output.read_bytes() == sentinel
    else:
        assert output.is_symlink()
        assert not (tmp_path / "missing").exists()


def test_cli_requires_explicit_output_and_help_needs_no_scientific_dependencies():
    help_result = subprocess.run(
        [sys.executable, str(SOURCE), "--help"], capture_output=True, text=True, timeout=10
    )
    assert help_result.returncode == 0
    assert "new directory" in help_result.stdout
    missing = subprocess.run(
        [sys.executable, str(SOURCE)], capture_output=True, text=True, timeout=10
    )
    assert missing.returncode == 2
    assert "output" in missing.stderr


def test_fresh_output_with_generated_predictions(tmp_path, monkeypatch, capsys):
    np = pytest.importorskip("numpy")
    module = example_module()

    class FakeModel:
        def fit(self, _inputs, _labels):
            return self

        def predict(self, inputs):
            labels = np.arange(len(inputs)) % 10
            return labels if inputs[0, 0] % 100 == 0 else (labels + 1) % 10

    fake_modules = {
        "sklearn": SimpleNamespace(__version__="generated-fixture"),
        "sklearn.datasets": SimpleNamespace(
            load_digits=lambda: SimpleNamespace(
                data=np.arange(20)[:, None] * 100 + np.arange(64)[None, :],
                target=np.arange(20) % 10,
            )
        ),
        "sklearn.linear_model": SimpleNamespace(LogisticRegression=lambda **_kwargs: None),
        "sklearn.model_selection": SimpleNamespace(
            train_test_split=lambda *_args, **_kwargs: (np.arange(10), np.arange(10, 20))
        ),
        "sklearn.pipeline": SimpleNamespace(make_pipeline=lambda *_args: FakeModel()),
        "sklearn.preprocessing": SimpleNamespace(StandardScaler=lambda: None),
    }
    for name, value in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, value)
    output = tmp_path / "new-attempt"
    module.run(output)
    assert {path.name for path in output.iterdir()} == {
        "input.json",
        "report.json",
        "provenance.json",
    }
    assert json.loads((output / "report.json").read_text())["passed"] is False
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["restoration_all_slices_pass"] is True
    assert provenance["sklearn_version"] == "generated-fixture"
    assert json.loads(capsys.readouterr().out)["evaluation_count"] == 10
