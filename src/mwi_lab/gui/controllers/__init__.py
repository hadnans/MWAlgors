"""Main-window controllers: handler mixins grouped by task (see controllers/README.md)."""

from mwi_lab.gui.controllers.data import DataController
from mwi_lab.gui.controllers.preprocessing import PreprocessingController
from mwi_lab.gui.controllers.algorithms import AlgorithmsController
from mwi_lab.gui.controllers.studies import StudiesController
from mwi_lab.gui.controllers.export import ExportController
from mwi_lab.gui.controllers.workbench import WorkbenchController

__all__ = ["DataController", "PreprocessingController", "AlgorithmsController", "StudiesController", "ExportController", "WorkbenchController"]
