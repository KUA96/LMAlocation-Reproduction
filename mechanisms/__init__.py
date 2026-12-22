"""Bind the frozen v4 imports to isolated support modules.

These aliases expose individual helpers. They provide no historical mechanism runner.
"""
import sys
from types import ModuleType

from shared import inspector, nlp_parser, semantic_inspector


def _bind_helper(package_name, module_name, implementation):
    name = f"{__name__}.{package_name}"
    parent = ModuleType(name)
    parent.__path__ = []
    setattr(parent, module_name, implementation)
    sys.modules[name] = parent
    sys.modules[f"{name}.{module_name}"] = implementation


_bind_helper("mechanism_2_v3_2", "semantic_inspector", semantic_inspector)
_bind_helper("mechanism_1", "independent_evidence", nlp_parser)

# Frozen contracts use this import name for the shared Inspector worker.
sys.modules[f"{__name__}.inspector_v3"] = inspector
