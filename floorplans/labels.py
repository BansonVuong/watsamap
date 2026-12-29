"""Where the title, legend, scale bar and compass are on every floor plan sheet.

For the title and legend, reads the words on the page, starts at the ones that
only those two have, and adds the lines of text above and below. The scale bar
and compass come from the scripts that read them. Saves every sheet's boxes to
labels.json, as top, bottom, left and right in grid cells: "text" for the title
and legend, and "marks" for the scale bar and compass.

Run: .venv/bin/python floorplans/labels.py
"""
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from math import hypot
from typing import NamedTuple

import cv2
import numpy as np
import pypdfium2 as pdfium
import pytesseract

from compass import find_compasses
from flood import LETTER, SHARPNESS, Grid, find_map, load_sheet
from scale import PDFS, ROOT, bar_area, sheet_bar, sheet_paths
from shapes import straight_lines

LABELS = ROOT / "floorplans/labels.json"

STARTS = re.compile("BUILDING N|LEGEND|WASHROOM")  # words to start from, such as "BUILDING No. 17"
KNOWN = re.compile("BUILDING|LEGEND|WASHROOM|ELEVATOR|UNIVERSITY|WATERLOO|UPDATED|PLAN|FLOOR")
SHRINK = 0.6   # how much smaller the picture is for reading

# How far apart text can be, in letter heights.
ACROSS = 5     # between words on a line: there is a wide gap after the M in "M  -  MENS WASHROOM"
DOWN = 1.5     # between lines

AROUND = 0.35  # how far the compass's letters reach past its needle, as a share of the needle's length


class Text(NamedTuple):
    """A word or a line of words, and the cells it spans."""
    words: str
    top: float
    bottom: float
    left: float
    right: float

    @property
    def height(self) -> float:
        return self.bottom - self.top


def letters_only(grid: Grid) -> Grid:
    """The page without anything too big to be a letter, with thin strokes thickened so they stay readable."""
    _, pieces, sizes, _ = cv2.connectedComponentsWithStats((grid > 0.3).astype(np.uint8))
    small = sizes[:, 2:4].max(1) < LETTER
    small[0] = False  # the background
    return cv2.dilate(grid*small[pieces], np.ones((3, 3), np.uint8))


def read_words(grid: Grid) -> list[Text]:
    """Every word on the page, reading it as it is turned now."""
    picture = cv2.resize((255 - grid*255).astype(np.uint8), None, fx=SHRINK, fy=SHRINK,
                         interpolation=cv2.INTER_AREA)
    # psm 11 looks for bits of text anywhere on the page.
    found = pytesseract.image_to_data(picture, config="--psm 11", output_type=pytesseract.Output.DICT)
    return [Text(word.upper(), top/SHRINK, (top + height)/SHRINK, left/SHRINK, (left + width)/SHRINK)
            for word, top, height, left, width
            in zip(found["text"], found["top"], found["height"], found["left"], found["width"])
            if re.search("[A-Za-z0-9]", word) and height/SHRINK < LETTER]


def gap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """The space between two ranges: less than 0 if they overlap."""
    return max(a_start, b_start) - min(a_end, b_end)


def same_line(a: Text, b: Text) -> bool:
    small, big = sorted((a.height, b.height))
    return (big < 2*small and gap(a.top, a.bottom, b.top, b.bottom) < -small/2
            and gap(a.left, a.right, b.left, b.right) < ACROSS*small)


def next_line(a: Text, b: Text) -> bool:
    """Whether one line is right above or below the other. Room numbers don't count, as they have no letters."""
    return (all(re.search("[A-Z]{3}", line.words) for line in (a, b))
            and gap(a.left, a.right, b.left, b.right) < 0
            and gap(a.top, a.bottom, b.top, b.bottom) < DOWN*max(a.height, b.height))


def join(texts: list[Text], touching) -> list[Text]:
    """Joins texts that touch, and the ones that touch those, until no more do."""
    joined, left = [], list(texts)
    while left:
        group = [left.pop()]
        for text in group:  # the group grows while we go through it
            group += [other for other in left if touching(text, other)]
            left = [other for other in left if other not in group]
        joined.append(Text(" ".join(text.words for text in sorted(group, key=lambda text: text.left)),
                           min(text.top for text in group), max(text.bottom for text in group),
                           min(text.left for text in group), max(text.right for text in group)))
    return joined


def find_labels(grid: Grid) -> list[list[int]]:
    """The title's and the legend's boxes, as top, bottom, left and right."""
    grid = grid.copy()
    campus = find_map(grid > 0.3) # find campus map 
    if campus:
        grid[campus] = 0 # delete campus map
    letters = letters_only(grid) # remove all walls
    best, turns, words = -1, 0, []
    for turn in (0, 1, 3):  # some sheets are sideways
        read = read_words(np.rot90(letters, turn))
        known = len({match for word in read for match in KNOWN.findall(word.words)})
        if known > best:
            best, turns, words = known, turn, read
        if known >= 3:
            break
    blocks = join(join(words, same_line), next_line)
    height, width = grid.shape
    boxes = []
    for block in blocks:
        if STARTS.search(block.words):
            top, bottom, left, right = (round(edge) for edge in block[1:])
            if turns == 1:  # turn the box back
                top, bottom, left, right = left, right, width - bottom, width - top
            elif turns == 3:
                top, bottom, left, right = height - right, height - left, top, bottom
            boxes.append([top, bottom, left, right])
    return sorted(boxes)


def find_marks(page) -> list[list[int]]:
    """The scale bar's box, with its numbers, and the compass's, with its letters."""
    areas = []
    bar, sideways = sheet_bar(page)
    if bar:
        areas.append(bar_area(bar, sideways))
    for compass in find_compasses(straight_lines(page)):
        xs, ys = zip(compass.tail, compass.tip)
        reach = AROUND*hypot(xs[1]-xs[0], ys[1]-ys[0])
        areas.append((min(xs)-reach, min(ys)-reach, max(xs)+reach, max(ys)+reach))
    return [[round(edge*SHARPNESS) for edge in (top, bottom, left, right)]
            for left, top, right, bottom in areas]


def read_labels(name: str) -> dict[str, list[list[int]]]:
    pdf = pdfium.PdfDocument(PDFS / f"{name}.pdf")
    return {"text": find_labels(load_sheet(name)), "marks": find_marks(pdf[0])}


if __name__ == "__main__":
    os.environ["OMP_THREAD_LIMIT"] = "1"  # one core each, as we read 8 sheets at once
    names = [path.stem for path in sheet_paths()]
    with ProcessPoolExecutor(8) as pool:
        labels = dict(zip(names, pool.map(read_labels, names)))
    LABELS.write_text("{\n" + ",\n".join(f" {json.dumps(name)}: {json.dumps(boxes)}"
                                         for name, boxes in labels.items()) + "\n}\n")
    for kind in ("text", "marks"):
        print(f"{sum(bool(boxes[kind]) for boxes in labels.values())} of {len(names)} sheets have {kind}")
