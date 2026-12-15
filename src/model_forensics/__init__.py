"""Old import name for :mod:`prediction_diff`, kept so existing code keeps working.

``import model_forensics.slice_finder`` returns the same module object as
``import prediction_diff.slice_finder``. New code should import ``prediction_diff``.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import warnings

import prediction_diff

warnings.warn(
    "model_forensics is now prediction_diff; the old name will be removed in a later release.",
    DeprecationWarning,
    stacklevel=2,
)

_OLD, _NEW = "model_forensics", "prediction_diff"


class _Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(_OLD + "."):
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        module = importlib.import_module(_NEW + spec.name[len(_OLD) :])
        sys.modules[spec.name] = module
        return module

    def exec_module(self, module):
        pass


if not any(isinstance(finder, _Alias) for finder in sys.meta_path):
    sys.meta_path.insert(0, _Alias())

__all__ = getattr(prediction_diff, "__all__", [])
__version__ = getattr(prediction_diff, "__version__", None)
