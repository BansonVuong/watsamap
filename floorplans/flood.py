"""Loads sheets as grids of numbers and flood fills them.

The fill pours into the blank space around a drawing and stops at any line, so
what it can't reach is the inside of something.
"""
import cv2
import numpy as np
import pypdfium2 as pdfium
from numpy.typing import NDArray

from scale import PDFS

Grid = NDArray[np.float32]  # how dark each cell is: 0 is blank and 1 is black
Mask = NDArray[np.bool_]    # yes or no for each cell, such as "is this ink?"
Box = tuple[slice, slice]   # a range of rows and a range of columns

SHARPNESS = 4    # grid cells per point
BLOCKED = 0.75   # more of the page unreached than this means a border stopped the water
STEP = 8         # cells to move inwards each time the water is still blocked


def load_sheet(name: str) -> Grid:
    """The page as a grid of cells: 0 is blank and 1 is black."""
    page = pdfium.PdfDocument(PDFS / f"{name}.pdf")[0]
    picture = page.render(scale=SHARPNESS).to_pil().convert("L")
    return 1 - np.asarray(picture, dtype=np.float32)/255


def thicken(ink: Mask, cells: int) -> Mask:
    """Grows every line by this many cells on each side: a cell turns dark if any of the 8 around it is."""
    for _ in range(cells):
        for axis in (0, 1):
            ink = ink | np.roll(ink, 1, axis) | np.roll(ink, -1, axis)
    return ink


def pour(ink: Mask, row: int = 0, column: int = 0) -> Mask:
    """Where water poured in at this cell gets to, going around the ink."""
    picture = np.where(ink, 255, 0).astype(np.uint8)
    cv2.floodFill(picture, None, (int(column), int(row)), 128)
    return picture == 128


def box_around(cells: Mask) -> Box:
    """The rows and columns that these cells span."""
    rows, columns = np.flatnonzero(cells.any(1)), np.flatnonzero(cells.any(0))
    return slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1)


def inside_border(ink: Mask) -> Box:
    """The rows and columns inside the border drawn around the page, or all of them if there is none.

    If water from the page's corner is blocked, tries again from the blocked
    part's four corners, moving inwards until it gets in. Then it spreads right
    up to the border, so the rows and columns it spans are the inside. All four
    corners are used because a wide building can split the page in two.
    """
    outside = pour(ink)
    if 1 - outside.mean() <= BLOCKED:
        return slice(None), slice(None)
    rows, columns = box_around(~outside)
    size = min(rows.stop - rows.start, columns.stop - columns.start)
    for inwards in range(STEP, size // 2, STEP):
        water = np.zeros_like(ink)
        for row in (rows.start + inwards, rows.stop - 1 - inwards):
            for column in (columns.start + inwards, columns.stop - 1 - inwards):
                if not (ink[row, column] or outside[row, column] or water[row, column]):
                    water |= pour(ink, row, column)
        if 1 - water[rows, columns].mean() <= BLOCKED:
            return box_around(water)
    raise ValueError("water never got inside the page border")


def flood_fill(grid: Grid, seal: int = 0) -> Mask:
    """Pours in from around the drawing and returns what it can't reach.

    seal thickens the lines by that many cells first, which closes gaps up to
    twice as wide, then takes the same amount back off the result. Anything on
    or outside the page's border is left out.
    """
    ink = grid > 0.3
    inside = inside_border(ink)
    margin = seal + 1  # blank space, so thick lines at the edge can't trap the pour
    thick = thicken(np.pad(ink[inside], margin), seal)
    shape = ~thicken(pour(thick), seal)  # growing the outside shrinks the shape back
    page = np.zeros_like(ink)
    page[inside] = shape[margin:-margin, margin:-margin]
    return page
