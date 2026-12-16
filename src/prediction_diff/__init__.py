"""Prediction Diff: compare two releases of a classifier case by case."""

from importlib.metadata import PackageNotFoundError, version

from prediction_diff.lineage import ArtifactChange, DiagnosticManifest, LineageManifest

try:
    __version__ = version("prediction-diff")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0+unknown"

__all__ = ["ArtifactChange", "DiagnosticManifest", "LineageManifest", "__version__"]
