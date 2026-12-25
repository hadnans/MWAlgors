"""Sort the Touchstone files of a chosen folder into a target scan and an empty scan (Qt-free)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional

from mwi_lab.io.loader import is_touchstone_path
from mwi_lab.io.multi_s2p import PAIR_PATTERNS, suggest_pair_from_filename

COORD_NAMES = ("coords.csv", "antenna_coords.csv", "coordinates.csv")


def is_empty_scan_name(name: str) -> bool:
    """True for folder names like "empty", "background", "reference", "ref_scan" or "bg"."""
    low = name.lower()
    if any(word in low for word in ("empty", "background", "reference")):
        return True
    return any(t.startswith(("ref", "bg")) or t.endswith(("ref", "bg")) for t in re.split(r"[^a-z]+", low) if t)


def touchstone_files(folder: str | Path) -> list[str]:
    return sorted(str(p) for p in Path(folder).rglob("*") if p.is_file() and is_touchstone_path(p))


def _pair_keys(files: list[str]) -> set:
    keys = set()
    for f in files:
        tx, rx, _ = suggest_pair_from_filename(Path(f).name)
        keys.add((tx, rx) if tx is not None else Path(f).name.lower())
    return keys


def _disjoint(groups: list[list[str]]) -> bool:
    seen: set = set()
    for files in groups:
        keys = _pair_keys(files)
        if seen & keys:
            return False
        seen |= keys
    return True


def _scan_name(path: str) -> str:
    """File name without its Tx/Rx part: "Phantom_Metal_T1_R2.s2p" -> "Phantom_Metal"."""
    stem = Path(path).stem
    for pat in PAIR_PATTERNS:
        m = pat.search(stem)
        if m:
            left, right = stem[: m.start()].strip("_- "), stem[m.end():].strip("_- ")
            return " ".join(x for x in (left, right) if x) or "scan"
    return stem.rstrip("0123456789").strip("_- ") or "scan"


def _split_by_name(files: list[str]) -> dict[str, list[str]]:
    """Several scans in one folder, told apart by their file names. One entry when they do not collide."""
    named: dict[str, list[str]] = {}
    for f in files:
        named.setdefault(_scan_name(f), []).append(f)
    paired = [g for g in named.values() if suggest_pair_from_filename(Path(g[0]).name)[0] is not None]
    return named if len(paired) > 1 and not _disjoint(paired) else {}


def _has_target(name: str) -> bool:
    return bool(re.search(r"target|metal|nail|tumou?r|object|inclusion|bone", name.lower()))


def split_files(files: Iterable[str], root: str | Path) -> dict:
    """Group `files` by subfolder of `root` and decide which group is the target and which is empty.

    Returns {"groups": {name: files}, "target": files, "empty": files or None,
    "group": target name, "empty_group": name, "choose": True when the user must pick}.
    Groups that hold the same (Tx, Rx) pairs are never merged. A folder whose file names describe several
    scans of the same pairs is split by name; there the reference prefers the phantom without the object.
    """
    root = Path(root)
    groups: dict[str, list[str]] = {}
    for f in sorted(str(x) for x in files):
        try:
            rel = Path(f).parent.relative_to(root).as_posix()
        except ValueError:
            rel = Path(f).parent.as_posix()
        groups.setdefault(rel, []).append(f)
    by_name = False
    for rel, members in list(groups.items()):
        named = _split_by_name(members)
        if named:
            by_name = True
            del groups[rel]
            groups.update({n if rel == "." else f"{rel}/{n}": fs for n, fs in named.items()})

    out = {"groups": groups, "target": [], "empty": None, "group": None, "empty_group": None, "choose": False}
    if len(groups) <= 1:
        out["target"] = next(iter(groups.values()), [])
        return out
    if by_name:
        targets = [g for g in groups if _has_target(g.rsplit("/", 1)[-1])]
        if len(targets) == 1:
            t = targets[0]
            need = _pair_keys(groups[t])
            fits = [g for g in groups if g != t and need <= _pair_keys(groups[g])]
            # same first word ("Phantom_...") = same phantom, better than an empty container
            word = re.split(r"[_\-\s]", t)[0]
            best = [g for g in fits if re.split(r"[_\-\s]", g)[0] == word] or [g for g in fits if is_empty_scan_name(g)]
            out["group"], out["target"] = t, groups[t]
            if best:
                out["empty_group"], out["empty"] = best[0], groups[best[0]]
        else:
            out["choose"] = True
        return out
    empties = [g for g in groups if g != "." and is_empty_scan_name(g)]
    others = [g for g in groups if g not in empties]
    if not others:
        empties, others = [], empties
    if len(empties) == 1:
        out["empty_group"], out["empty"] = empties[0], groups[empties[0]]
    if len(others) == 1:
        out["group"], out["target"] = others[0], groups[others[0]]
    elif len(empties) <= 1 and _disjoint([groups[g] for g in others]):
        out["target"] = sorted(f for g in others for f in groups[g])
    else:
        out["choose"] = True
    return out


def split_scan_folder(folder: str | Path) -> dict:
    return split_files(touchstone_files(folder), folder)


def find_coords_file(*folders: str | Path) -> Optional[str]:
    for folder in folders:
        for name in COORD_NAMES:
            p = Path(folder) / name
            if p.is_file():
                return str(p)
    return None


def needs_pairs(files: list[str]) -> bool:
    """A single multiport file carries its own port numbering."""
    return not (len(files) == 1 and Path(files[0]).suffix.lower() not in (".s1p", ".s2p", ".sxp"))


def suggested_antennas(files: list[str]) -> tuple[list[tuple[int, int]], bool]:
    """1-based (Tx, Rx) antenna numbers suggested by the file names, and True when all names were readable."""
    raw = [suggest_pair_from_filename(Path(f).name)[:2] for f in files]
    values = [v for pair in raw for v in pair if v is not None]
    offset = 0 if values and min(values) == 1 else 1  # 0-based names start at antenna 1 too
    pairs, ok = [], True
    for i, (tx, rx) in enumerate(raw):
        if tx is None or rx is None:
            ok = False
            pairs.append((i + 1, i + 1))
        else:
            pairs.append((tx + offset, rx + offset))
    return pairs, ok
