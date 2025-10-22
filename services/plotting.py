"""Plotting utilities shared across tools/services.

Ensures a headless Matplotlib backend and provides a helper to persist
any open figures to the local `plots/` directory.
"""

from __future__ import annotations

import os
from datetime import datetime

import matplotlib

# Use a headless backend suitable for servers/CLI before importing pyplot
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (import after backend selection)


def save_open_figures() -> list[str]:
    """Save any currently open matplotlib figures to the local plots/ directory.

    Returns a list of saved file paths (relative paths). Never raises.
    """
    try:
        figure_numbers = plt.get_fignums()
        if not figure_numbers:
            return []

        plots_dir = os.path.join(os.getcwd(), "plots")
        os.makedirs(plots_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        saved_paths: list[str] = []
        for index, num in enumerate(figure_numbers, start=1):
            fig = plt.figure(num)
            filename = f"plot-{timestamp}-{index}.png"
            path = os.path.join(plots_dir, filename)
            try:
                fig.savefig(path, bbox_inches="tight")
                saved_paths.append(os.path.relpath(path))
            finally:
                plt.close(fig)
        return saved_paths
    except Exception:
        # If anything goes wrong with saving, do not block execution
        return []


__all__ = ["plt", "save_open_figures"]


