"""Borrows a scale for sheets without a scale bar from another floor.

So far: finds which floors each one could borrow from, and loads sheets as
grids of numbers ready to compare.

Run: .venv/bin/python floorplans/borrow.py
"""
import json

import numpy as np

from flood import load_sheet
from scale import SCALES

SHAVE = 2        # cells to shave off every edge, so thin lines vanish


def load_scales() -> dict[str, float | None]:
    """Every sheet's metres per point, or None if it has no scale."""
    return {name: sheet["metresPerPoint"]
            for name, sheet in json.loads(SCALES.read_text()).items()}


def lenders(name, scales) -> list[str]:
    """The other floors of the same building that have a scale."""
    building = name[:3]  # sheet names start with the building's number
    return [other for other, scale in scales.items()
            if other[:3] == building and other != name and scale]


def shrink(ink) -> np.ndarray:
    """Shaves one cell off every edge: a cell stays only if all 8 around it are ink."""
    for axis in (0, 1):
        ink = ink & np.roll(ink, 1, axis) & np.roll(ink, -1, axis)
    return ink


def thick_parts(grid) -> np.ndarray:
    """Where the grid has thick ink, such as walls. Thin lines and text are dropped."""
    ink = grid > 0.5
    for _ in range(SHAVE):
        ink = shrink(ink)
    for _ in range(SHAVE):
        ink = ~shrink(~ink)  # shrinking the blank part grows the ink back
    return ink


if __name__ == "__main__":
    scales = load_scales()
    for name in (n for n, scale in scales.items() if not scale):
        print(f"{name}: grid {load_sheet(name).shape}, can borrow from {lenders(name, scales) or 'nothing'}")
