"""Backward-compatible import path. The algorithms now live one-per-file in ``time_domain/`` and
``frequency_domain/``; edit them there."""

from mwi_lab.algorithms._core.results import make_result as _make_result  # noqa: F401
from mwi_lab.algorithms._core.results import otsu_window_mask as _otsu_window_mask  # noqa: F401
from mwi_lab.algorithms.frequency_domain.bpa import run_bpa  # noqa: F401
from mwi_lab.algorithms.time_domain.cf_das import run_cf_das  # noqa: F401
from mwi_lab.algorithms.time_domain.das import run_das  # noqa: F401
from mwi_lab.algorithms.time_domain.dmas import run_dmas  # noqa: F401
from mwi_lab.algorithms.time_domain.micf_dmas import run_micf_dmas  # noqa: F401
from mwi_lab.algorithms.time_domain.mvdr import run_mvdr  # noqa: F401
