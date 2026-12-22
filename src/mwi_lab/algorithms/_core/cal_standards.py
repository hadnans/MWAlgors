"""Load calibration standards (skrf Networks) from ds.calibration_info / ds.metadata."""
from __future__ import annotations

from typing import Any

import numpy as np


def get_network(ds, key: str, required: bool = True, section: str = ""):
    """Return an skrf Network for `key` (Network, Touchstone path, or (f, s) tuple) or None/ValueError."""
    import skrf as rf

    val: Any = None
    for src in (getattr(ds, "calibration_info", None) or {}, getattr(ds, "metadata", None) or {}):
        sec = src.get(section) if section and isinstance(src.get(section), dict) else None
        if sec is not None and key in sec:
            val = sec[key]
        elif key in src:
            val = src[key]
        if val is not None:
            break
    if val is None:
        if required:
            raise ValueError(f"missing calibration standard '{key}': set ds.calibration_info['{key}'] (Network, .sNp path or (freq, s)).")
        return None
    if isinstance(val, rf.Network):
        return val
    if isinstance(val, str):
        return rf.Network(val)
    f, s = val
    return rf.Network(f=np.asarray(f), s=np.asarray(s), f_unit="hz")
