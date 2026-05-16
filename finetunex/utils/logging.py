"""Rich-powered logging utilities."""

from __future__ import annotations

import logging
import sys
from typing import Optional

from rich.console import Console
from rich.logging import RichHandler

_console = Console(stderr=True)
_configured = False


def setup_rich_logging(level: int = logging.INFO, debug: bool = False) -> None:
    global _configured
    if _configured:
        return

    if debug:
        level = logging.DEBUG

    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[
            RichHandler(
                console=_console,
                rich_tracebacks=True,
                show_path=debug,
                markup=True,
            )
        ],
        force=True,
    )
    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a logger with the given name, ensuring rich logging is set up."""
    setup_rich_logging()
    return logging.getLogger(name)
