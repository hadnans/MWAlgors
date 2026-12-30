"""Internal names said in plain words (Qt-free). Users see antennas counted from 1 and no underscores."""

from __future__ import annotations

import re
from functools import lru_cache

_SPECIAL = {"hann_apodized": "Hann window", "radial_spreading": "Radial spreading", "lowpass_impulse": "Lowpass, impulse",
            "lowpass_step": "Lowpass, step", "tdr_impulse": "Pulse response", "tdr_step": "Step response",
            "real_time": "Real time", "offline_high_accuracy": "Offline, high accuracy", "v_p": "Phase velocity",
            "eps_r": "εr", "eps_inf": "ε∞", "d_eps": "Δε"}
_RAW = re.compile(r"\b[a-z]+(?:_[a-z0-9]+)+\b")


@lru_cache(maxsize=1)
def _algorithm_names() -> dict[str, str]:
    from mwi_lab.algorithms.registry import build_algorithm_registry

    return {aid: e.manifest.name for aid, e in build_algorithm_registry().items()}


def nice_name(key: str) -> str:
    """One internal key (algorithm, tissue, goal, step, choice) as a person would say it."""
    key = str(key)
    if key in _SPECIAL:
        return _SPECIAL[key]
    if not _RAW.fullmatch(key):
        return key
    name = _algorithm_names().get(key)
    if name and not _RAW.search(name):
        return name
    words = key.replace("_", " ")
    return words[0].upper() + words[1:]


def nice_text(text: str) -> str:
    """The same for every internal key inside a sentence."""
    return _RAW.sub(lambda m: nice_name(m.group()), str(text))


def pair_label(tx: int, rx: int) -> str:
    """Antenna pair counted from 1; `tx` and `rx` count from 0."""
    return f"{int(tx) + 1} → {int(rx) + 1}"
