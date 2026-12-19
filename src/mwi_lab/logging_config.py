"""Central logging configuration for mwi_lab (engine + GUI).

The log file is ``<project root>/logs/mwi_lab.log`` when running from a source
checkout, otherwise ``~/.mwi_lab/logs/mwi_lab.log``. The environment variable
``MWI_LAB_LOG_DIR`` overrides both (used by the test-suite to isolate logs).
"""

from __future__ import annotations

from logging.handlers import RotatingFileHandler
from pathlib import Path
import logging
import os

LOGGER_NAME = "mwi_lab"
_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(threadName)s | %(message)s"


def default_log_dir() -> Path:
    """Return the directory used for ``mwi_lab.log`` (see module docstring)."""
    env = os.environ.get("MWI_LAB_LOG_DIR")
    if env:
        return Path(env)
    root = Path(__file__).resolve().parents[2]
    if (root / "pyproject.toml").exists():
        return root / "logs"
    return Path.home() / ".mwi_lab" / "logs"


def configure_logging(log_dir: Path | None = None, level: int = logging.INFO) -> Path:
    """Attach (once) a rotating file handler to the ``mwi_lab`` logger and return the log path."""
    log_dir = Path(log_dir) if log_dir is not None else default_log_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "mwi_lab.log"
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    for h in list(logger.handlers):
        if isinstance(h, RotatingFileHandler) and Path(h.baseFilename) == log_path.resolve():
            return log_path
        if isinstance(h, RotatingFileHandler):
            logger.removeHandler(h)
            h.close()
    handler = RotatingFileHandler(log_path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter(_FORMAT))
    logger.addHandler(handler)
    return log_path


def get_logger(name: str = "") -> logging.Logger:
    """Return a child logger of the package logger (``mwi_lab.<name>``)."""
    return logging.getLogger(f"{LOGGER_NAME}.{name}" if name else LOGGER_NAME)
