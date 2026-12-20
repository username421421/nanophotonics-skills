"""Shared setup for the scientific-plotting regression tests.

Run from the repository root:
    python -m unittest discover -s skills/scientific-plotting/tests -v
or from the skill folder:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import logging
import sys
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

SKILL_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = SKILL_DIR / "scripts"
ASSETS_DIR = SKILL_DIR / "assets"
REFERENCES_DIR = SKILL_DIR / "references"
STYLE_FILE = ASSETS_DIR / "house_style.mplstyle"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


class _Collector(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@contextmanager
def matplotlib_log_records():
    """Collect WARNING-or-worse log records from Matplotlib.

    Matplotlib reports a bad rc/style value through logging, not through the
    warnings module, so `warnings.simplefilter("error")` alone misses it.
    """
    logger = logging.getLogger("matplotlib")
    handler = _Collector()
    logger.addHandler(handler)
    try:
        yield handler.records
    finally:
        logger.removeHandler(handler)
