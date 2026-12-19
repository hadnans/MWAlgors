"""Modular UI panel widgets for mwi_lab."""

from mwi_lab.gui.panels.algorithms_panel import AlgorithmsPanel
from mwi_lab.gui.panels.comparison_panel import ComparisonPanel
from mwi_lab.gui.panels.data_panel import DataPanel
from mwi_lab.gui.panels.dsp_panel import DSPToolboxPanel
from mwi_lab.gui.panels.export_panel import ExportPanel
from mwi_lab.gui.panels.geometry_panel import GeometryPanel
from mwi_lab.gui.panels.mldl_panel import MLDLPanel
from mwi_lab.gui.panels.optimization_panel import OptimizationPanel
from mwi_lab.gui.panels.pipelines_panel import PipelinesPanel
from mwi_lab.gui.panels.preprocessing_panel import PreprocessingPanel
from mwi_lab.gui.panels.recommender_panel import RecommenderPanel
from mwi_lab.gui.panels.sparam_panel import SParamCurvesPanel
from mwi_lab.gui.panels.validation_panel import ValidationPanel

__all__ = [
    "DataPanel",
    "SParamCurvesPanel",
    "ValidationPanel",
    "PreprocessingPanel",
    "DSPToolboxPanel",
    "GeometryPanel",
    "AlgorithmsPanel",
    "PipelinesPanel",
    "ComparisonPanel",
    "OptimizationPanel",
    "MLDLPanel",
    "RecommenderPanel",
    "ExportPanel",
]
