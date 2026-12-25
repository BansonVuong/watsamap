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
SIDE = 400       # cells: the shortest side a campus map can have
CORNER = 12      # cells two lines can miss each other by and still make a corner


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


def long_lines(ink: Mask) -> list[list[int]]:
    """Every level line at least SIDE long, as its top, bottom, left and right."""
    count = cv2.boxFilter(ink.astype(np.uint8), cv2.CV_32S, (SIDE, 1), anchor=(0, 0),
                          normalize=False, borderType=cv2.BORDER_CONSTANT)
    starts = (count == SIDE).astype(np.uint8)  # this cell and the next SIDE - 1 to its right are all ink
    found = cv2.connectedComponentsWithStats(starts)[2][1:]  # the first is the background
    return [[y, y + height, x, x + width + SIDE - 1] for x, y, width, height, _ in found.tolist()]


def rectangles(ink: Mask) -> list[list[int]]:
    """Every big rectangle made by four long lines, as its top, bottom, left and right outer edges."""
    level, upright = long_lines(ink), long_lines(ink.T)  # turned on its side, upright lines are level
    found = []
    for left, _, left_top, left_bottom in upright:
        for _, right, right_top, right_bottom in upright:
            if right - left < SIDE:
                continue
            across = [line for line in level if line[2] <= left + CORNER and line[3] >= right - CORNER]
            for top, *_ in across:
                for _, bottom, *_ in across:
                    if (bottom - top >= SIDE and (bottom - top)*(right - left) <= ink.size/4
                            and max(left_top, right_top) <= top + CORNER
                            and min(left_bottom, right_bottom) >= bottom - CORNER):
                        found.append([top, bottom, left, right])
    return found


def find_map(ink: Mask) -> Box | None:
    """The campus map's box: a rectangle with no thick walls inside and blank space around it.

    One with something drawn in it is picked over an empty one.
    """
    walls = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    best = None
    for top, bottom, left, right in rectangles(ink):
        inside = slice(top + 8, bottom - 8), slice(left + 8, right - 8)
        rows, columns = slice(top, bottom), slice(left, right)
        strips = [ink[max(top - 24, 0):max(top - 10, 0), columns], ink[bottom + 10:bottom + 24, columns],
                  ink[rows, max(left - 24, 0):max(left - 10, 0)], ink[rows, right + 10:right + 24]]
        around = max(strip.mean() if strip.size else 0 for strip in strips)
        thick = walls[inside].mean()
        if thick < 0.01 and around < 0.03:
            rank = ink[inside].mean() < 0.03, thick + around, -(bottom - top)*(right - left)
            if best is None or rank < best[0]:
                best = rank, (slice(max(top - 2, 0), bottom + 2), slice(max(left - 2, 0), right + 2))
    return best and best[1]


def flood_fill(grid: Grid, seal: int = 0) -> Mask:
    """Pours in from around the drawing and returns what it can't reach.

    seal thickens the lines by that many cells first, which closes gaps up to
    twice as wide, then takes the same amount back off the result. The campus
    map and anything on or outside the page's border are left out.
    """
    ink = grid > 0.3
    inside = inside_border(ink)  # before the map goes, as a map can sit on the border
    campus = find_map(ink)
    if campus:
        ink[campus] = False
    margin = seal + 1  # blank space, so thick lines at the edge can't trap the pour
    thick = thicken(np.pad(ink[inside], margin), seal)
    shape = ~thicken(pour(thick), seal)  # growing the outside shrinks the shape back
    page = np.zeros_like(ink)
    page[inside] = shape[margin:-margin, margin:-margin]
    return page
