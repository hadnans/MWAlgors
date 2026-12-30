"""Typed lengths and simple antenna layouts (Qt-free)."""

from __future__ import annotations

import math
import re

import numpy as np

_NUMBER = re.compile(r"^[+-]?(\d+([.,]\d*)?|[.,]\d+)([eE][+-]?\d+)?$")


def parse_number(text: str) -> float:
    """A number typed by a person; a decimal comma is accepted. Raises ValueError on anything else."""
    s = str(text).strip()
    if not _NUMBER.match(s):
        raise ValueError(f"Not a number: {text!r}")
    value = float(s.replace(",", "."))
    if not math.isfinite(value):
        raise ValueError(f"Not a finite number: {text!r}")
    return value


def parse_length_mm(text: str) -> float:
    """A length in millimetres: "80", "80.0", "80,0" and "80 mm" all give 80.0."""
    s = str(text).strip()
    if s.lower().endswith("mm"):
        s = s[:-2]
    return parse_number(s)


def parse_places(text: str, total: int) -> list[int]:
    """Places on a ring, counted from 1: "1-4", "1, 3, 5" or a mix. Raises ValueError with the reason."""
    out: list[int] = []
    for part in re.split(r"[,;\s]+", re.sub(r"\s*[-–]\s*", "-", text.strip())):
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            raise ValueError(f"Write the places like 1-4 or 1, 3, 5 (not {text!r}).")
        a = int(m[1])
        b = int(m[2] or a)
        out += range(a, b + 1) if b >= a else range(a, b - 1, -1)
    if any(p < 1 or p > total for p in out):
        raise ValueError(f"This ring has the places 1 to {total}.")
    if len(set(out)) < len(out):
        raise ValueError("Two antennas cannot be on the same place.")
    return out


def array_positions(
    layout: str,
    n: int,
    size_m: float,
    start_deg: float = 0.0,
    clockwise: bool = False,
    z_m: float = 0.0,
) -> np.ndarray:
    """[n, 3] antenna positions. `size_m` is the radius of a "ring" or the total length of a "line"."""
    n = max(1, int(n))
    z = np.full(n, float(z_m))
    if layout == "ring":
        step = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        ang = np.deg2rad(start_deg) + (-step if clockwise else step)
        return np.column_stack([size_m * np.cos(ang), size_m * np.sin(ang), z])
    if layout == "line":
        xs = np.linspace(-size_m / 2.0, size_m / 2.0, n) if n > 1 else np.array([0.0])
        return np.column_stack([xs, np.zeros(n), z])
    raise ValueError(f"Unknown antenna layout: {layout}")
