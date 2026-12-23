"""Desktop entry point for the Microwave Imaging & Sensing Analysis Laboratory."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src/ is on sys.path when run directly without editable install
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mwi_lab.gui.errors import enable_faulthandler  # noqa: E402

enable_faulthandler()

from mwi_lab.gui.startup import launch_gui  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(launch_gui(sys.argv))
