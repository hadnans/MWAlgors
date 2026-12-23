"""Reciprocity error between the two directions of an antenna pair.

Only directions that were actually measured are compared. An unmeasured direction is stored as
zeros in ``S``; comparing against it would always give 141 % whatever the data looks like.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

#: A direction whose peak magnitude is below this holds no measurement.
EMPTY_LEVEL = 1e-8


def pair_error(forward: np.ndarray, reverse: np.ndarray) -> Optional[float]:
    """Return ``||a - b|| / rms(||a||, ||b||)``, or None when either direction was not measured."""
    a, b = np.asarray(forward), np.asarray(reverse)
    if a.size == 0 or np.max(np.abs(a)) <= EMPTY_LEVEL or np.max(np.abs(b)) <= EMPTY_LEVEL:
        return None
    scale = np.sqrt((np.linalg.norm(a) ** 2 + np.linalg.norm(b) ** 2) / 2.0)
    return float(np.linalg.norm(a - b) / scale)


def matrix_errors(S: np.ndarray) -> dict[tuple[int, int], float]:
    """Error of every antenna pair (i < j) of ``S[tx, rx, f]`` measured in both directions."""
    n = min(S.shape[0], S.shape[1])
    errors: dict[tuple[int, int], float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            err = pair_error(S[i, j], S[j, i])
            if err is not None:
                errors[(i, j)] = err
    return errors


def format_error(error: Optional[float]) -> str:
    """Percentage text, or a plain statement that there was nothing to compare."""
    return "not measured (one direction only)" if error is None else f"{error * 100:.2f}%"
