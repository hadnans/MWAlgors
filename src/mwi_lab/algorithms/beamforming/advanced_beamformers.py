"""Backward-compatible import path. Edit the algorithms in their own files instead."""

from mwi_lab.algorithms.calibration.holography import run_holography  # noqa: F401
from mwi_lab.algorithms.frequency_domain.clean import run_clean  # noqa: F401
from mwi_lab.algorithms.frequency_domain.huygens import run_huygens_principle  # noqa: F401
from mwi_lab.algorithms.frequency_domain.rma import run_rma  # noqa: F401
from mwi_lab.algorithms.time_domain.itdas import run_itdas  # noqa: F401
