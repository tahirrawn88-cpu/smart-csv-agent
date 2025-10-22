"""Lightweight logging utility for consistent console output."""

from __future__ import annotations

import logging


def get_logger(name: str = "coding_agent") -> logging.Logger:
    """Return a configured logger with a simple format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        logger.addHandler(handler)
    return logger


__all__ = ["get_logger"]


