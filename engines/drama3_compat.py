"""Compatibility import hook mapping legacy `experiments.optimization.*` paths for protected FP8 code."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
from types import ModuleType

_LEGACY_PREFIX = "experiments.optimization"
_CANONICAL_PREFIX = "experiments.drama3.optimization.fp8"


class _LegacyOptLoader(importlib.abc.Loader):
    def __init__(self, target_name: str) -> None:
        self.target_name = target_name

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        target = importlib.import_module(self.target_name)
        sys.modules[spec.name] = target
        return target

    def exec_module(self, module: ModuleType) -> None:
        return None


class _LegacyOptFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path=None, target=None):
        if fullname != _LEGACY_PREFIX and not fullname.startswith(_LEGACY_PREFIX + "."):
            return None
        suffix = fullname[len(_LEGACY_PREFIX):]
        target_name = _CANONICAL_PREFIX + suffix
        target_spec = importlib.util.find_spec(target_name)
        if target_spec is None:
            return None
        is_pkg = target_spec.submodule_search_locations is not None
        spec = importlib.machinery.ModuleSpec(
            name=fullname,
            loader=_LegacyOptLoader(target_name),
            origin=target_spec.origin,
            is_package=is_pkg,
        )
        if is_pkg:
            spec.submodule_search_locations = list(target_spec.submodule_search_locations)
        return spec


def install_legacy_fp8_module_aliases() -> None:
    """Register `experiments.optimization.*` -> `experiments.drama3.optimization.fp8.*` once."""
    if any(isinstance(finder, _LegacyOptFinder) for finder in sys.meta_path):
        return
    sys.meta_path.insert(0, _LegacyOptFinder())
