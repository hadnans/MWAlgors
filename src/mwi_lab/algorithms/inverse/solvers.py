"""Backward-compatible import path. The solvers now live one-per-file in ``multistatic/``,
``regularized_inverse/`` and ``nonlinear_inverse/``; edit them there."""

from mwi_lab.algorithms._core.operators import extract_data_and_operator as _extract_data_and_operator  # noqa: F401
from mwi_lab.algorithms._core.results import finalize_chi_result as _finalize_chi_result  # noqa: F401
from mwi_lab.algorithms.multistatic.adjoint import run_adjoint_inversion  # noqa: F401
from mwi_lab.algorithms.nonlinear_inverse.csi import run_csi  # noqa: F401
from mwi_lab.algorithms.nonlinear_inverse.level_set import run_level_set  # noqa: F401
from mwi_lab.algorithms.nonlinear_inverse.mr_gni import run_mr_gni  # noqa: F401
from mwi_lab.algorithms.regularized_inverse.born_tikhonov import run_born_tikhonov  # noqa: F401
from mwi_lab.algorithms.regularized_inverse.fista import run_fista_l1  # noqa: F401
from mwi_lab.algorithms.regularized_inverse.omp import run_omp  # noqa: F401
from mwi_lab.algorithms.regularized_inverse.rytov import run_rytov  # noqa: F401
from mwi_lab.algorithms.regularized_inverse.tsvd import run_tsvd  # noqa: F401
from mwi_lab.algorithms.regularized_inverse.tv_regularization import run_tv_regularization  # noqa: F401
from mwi_lab.algorithms.regularized_inverse.wiener_deconvolution import run_wiener_deconvolution  # noqa: F401
