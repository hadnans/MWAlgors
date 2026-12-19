"""Microwave Imaging & Sensing Analysis Laboratory (mwi_lab)."""

from __future__ import annotations

import importlib.util

__version__ = "0.1.0"

C0: float = 299_792_458.0
EPS0: float = 8.8541878128e-12
MU0: float = 4.0e-7 * 3.141592653589793


def check_optional_dependency(pkg_name: str) -> bool:
    """Check cleanly whether an optional dependency is importable."""
    return importlib.util.find_spec(pkg_name) is not None


HAS_TORCH: bool = check_optional_dependency("torch")
HAS_XGBOOST: bool = check_optional_dependency("xgboost")

__all__ = [
    "__version__",
    "C0",
    "EPS0",
    "MU0",
    "HAS_TORCH",
    "HAS_XGBOOST",
    "check_optional_dependency",
]
