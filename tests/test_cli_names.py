"""The prediction-diff command and the old names that still point to it."""

import subprocess
import sys
import warnings

import pytest

from prediction_diff import cli


def test_old_import_name_is_the_same_module():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import model_forensics.slice_finder as old
    import prediction_diff.slice_finder as new

    assert old is new


def test_old_import_name_warns():
    code = "import warnings; warnings.simplefilter('error'); import model_forensics"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode != 0
    assert "prediction_diff" in result.stderr


def test_usage_lists_every_command(capsys):
    assert cli.main([]) == 2
    out = capsys.readouterr().out
    for name in cli.COMMANDS:
        assert f"  {name} " in out


def test_unknown_command_is_refused(capsys):
    assert cli.main(["nope"]) == 2
    assert "unknown command" in capsys.readouterr().err


@pytest.mark.parametrize("name", sorted(cli.COMMANDS))
def test_each_command_has_help(name):
    result = subprocess.run(
        [sys.executable, "-m", "prediction_diff.cli", name, "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert f"prediction-diff {name}" in result.stdout
