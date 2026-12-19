"""Backward-compatible import path. Edit ``multistatic/tr_music.py`` / ``preprocessing/svd_clutter.py``."""

from mwi_lab.algorithms.multistatic.tr_music import run_tr_music  # noqa: F401
from mwi_lab.algorithms.preprocessing.svd_clutter import svd_clutter_projection  # noqa: F401
