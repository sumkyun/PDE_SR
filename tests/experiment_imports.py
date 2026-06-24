"""Test helpers for importing numbered experiment packages by path.

The experiments root intentionally contains only numbered folders such as
``02_strict_v2_llm_method_validation``. Those names are valid filesystem
folders but not valid Python package identifiers, so tests load them through
stable synthetic module names instead of adding compatibility files under
``experiments/``.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]


def load_numbered_experiment(alias: str, folder: str) -> ModuleType:
    package_dir = ROOT / "experiments" / folder
    init_file = package_dir / "__init__.py"
    module_name = f"numbered_experiments.{alias}"

    if module_name in sys.modules:
        return sys.modules[module_name]

    parent_name = "numbered_experiments"
    if parent_name not in sys.modules:
        parent = ModuleType(parent_name)
        parent.__path__ = []  # type: ignore[attr-defined]
        sys.modules[parent_name] = parent

    if init_file.exists():
        spec = importlib.util.spec_from_file_location(
            module_name,
            init_file,
            submodule_search_locations=[str(package_dir)],
        )
    else:
        spec = importlib.util.spec_from_file_location(
            module_name,
            package_dir / "__synthetic__.py",
            submodule_search_locations=[str(package_dir)],
        )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load numbered experiment package: {package_dir}")

    module = importlib.util.module_from_spec(spec)
    module.__path__ = [str(package_dir)]  # type: ignore[attr-defined]
    sys.modules[module_name] = module
    if init_file.exists():
        spec.loader.exec_module(module)
    return module


def load_submodule(package: ModuleType, name: str) -> ModuleType:
    module = importlib.import_module(f"{package.__name__}.{name}")
    setattr(package, name, module)
    return module


strict_v2 = load_numbered_experiment("strict_v2_llm_method_validation", "02_strict_v2_llm_method_validation")
strict_v3 = load_numbered_experiment(
    "strict_v3_diverse_3000_template_benchmark",
    "03_strict_v3_diverse_3000_template_benchmark",
)


# Attach commonly used experiment-local modules for tests.
load_submodule(strict_v2, "strict_v2_adapter")
load_submodule(strict_v2, "pilot_utils")
load_submodule(strict_v2, "iterative_sr_pilot")
load_submodule(strict_v2, "strict_v2_terms")
load_submodule(strict_v3, "heat_llm_top_effect_runner")
load_submodule(strict_v3, "rhs_sidecar_adapter")
