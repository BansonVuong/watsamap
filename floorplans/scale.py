"""The scale of every floor plan sheet.

So far: finds the printed scale bar on each sheet. A bar is a row of solid
black blocks touching corner to corner, alternating between two rows. Some
sheets have it drawn sideways, running up or down the page. Then reads the
numbers printed above the bar, and works out how many metres one point covers.
Saves them all to scales.json; a sheet without a bar gets null.

Run: .venv/bin/python floorplans/scale.py
"""
import json
import re
from concurrent.futures import ProcessPoolExecutor
from ctypes import byref, c_int
from pathlib import Path
from typing import NamedTuple

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
import pytesseract
from PIL import Image

from shapes import corners

ROOT = Path(__file__).resolve().parents[1]
PDFS = ROOT / "output/waterloo-floor-plans/pdfs"
SCALES = ROOT / "floorplans/scales.json"

TOUCH = 0.5       # points (1/72 inch) two edges may differ by and still touch
MIN_BLOCKS = 4    # fewer than this could be a coincidence
FOOT = 0.3048     # metres
DPI = 300         # how sharply to draw the page for reading


class Box(NamedTuple):
    """The outer edges of a shape, in points from the page's top left."""
    left: float
    top: float
    right: float
    bottom: float


def sheet_paths() -> list[Path]:
    """Every floor plan PDF, in name order."""
    return sorted(PDFS.glob("*.pdf"))


def near(a, b) -> bool:
    return abs(a-b) <= TOUCH


def is_filled(shape) -> bool:
    fill, outline = c_int(), c_int()
    pdfium_c.FPDFPath_GetDrawMode(shape, byref(fill), byref(outline))
    return fill.value != pdfium_c.FPDF_FILLMODE_NONE


def solid_blocks(page) -> list[Box]:
    """The box of every filled shape big enough to see."""
    blocks = set()
    for shape in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_PATH]):
        if not is_filled(shape):
            continue
        xs, ys = zip(*corners(shape, page))
        box = Box(*(round(v, 1) for v in (min(xs), min(ys), max(xs), max(ys))))
        if box.right-box.left > 2 and box.bottom-box.top > 2:
            blocks.add(box)  # a block's two triangles share one box
    return sorted(blocks)


def follows(a, b) -> bool:
    """True if block b starts at a's right edge, in the row above or below."""
    same_height = near(a.bottom-a.top, b.bottom-b.top)
    corner = near(a.bottom, b.top) or near(a.top, b.bottom)
    return near(a.right, b.left) and same_height and corner


def turned(box) -> Box:
    """The box with x and y swapped, so a sideways bar runs left to right."""
    return Box(box.top, box.left, box.bottom, box.right)


def find_bars(blocks) -> list[list[Box]]:
    """Every run of corner-to-corner blocks, as lists of blocks.

    The blocks must be sorted, so a bar is always entered at its left end."""
    bars, used = [], set()
    for first in blocks:
        if first in used:
            continue
        run = [first]
        while True:
            # After two blocks, the next must return to the row before last.
            after = next((b for b in blocks if follows(run[-1], b)
                          and (len(run) < 2 or near(b.top, run[-2].top))), None)
            if after is None:
                break
            run.append(after)
        if len(run) >= MIN_BLOCKS:
            bars.append(run)
            used.update(run)
    return bars


def sheet_bar(page) -> tuple[list[Box] | None, bool]:
    """The sheet's scale bar, if it has one, and whether it is sideways."""
    blocks = solid_blocks(page)
    bars = find_bars(blocks)
    if bars:
        return bars[0], False
    bars = find_bars(sorted(turned(b) for b in blocks))
    return (bars[0], True) if bars else (None, False)


def bar_area(bar, sideways) -> Box:
    """The box around the bar and its labels. The bar is two blocks tall, with
    two more blocks of space above it for the numbers and two below for the ratio."""
    block = bar[0].bottom-bar[0].top
    area = Box(bar[0].left-1.5*block, min(b.top for b in bar)-2*block,
               bar[-1].right+1.5*block, max(b.bottom for b in bar)+2*block)
    return turned(area) if sideways else area


def bar_picture(page, bar, sideways) -> Image.Image:
    """The bar and its labels, upright."""
    area = bar_area(bar, sideways)
    width, height = page.get_size()
    # How much to leave off the left, bottom, right and top of the page.
    cut = [max(0, v) for v in (area.left, height-area.bottom, width-area.right, area.top)]
    picture = page.render(scale=DPI/72, crop=cut).to_pil().convert("L")  # 72 points per inch
    if sideways:
        # The smallest blocks are at the zero end, which belongs on the left.
        zero_on_top = bar[0].right-bar[0].left < bar[-1].right-bar[-1].left
        picture = picture.transpose(Image.Transpose.ROTATE_90 if zero_on_top
                                    else Image.Transpose.ROTATE_270)
    return picture


def read_numbers(picture) -> str:
    """The numbers above the bar, as text. They are in the picture's top third."""
    numbers = picture.crop((0, 0, picture.width, picture.height//3))
    # psm 6 is a block of text: bits of other labels can show above the numbers.
    return pytesseract.image_to_string(
        numbers, config="--psm 6 -c tessedit_char_whitelist=0123456789.mM").strip()


def bar_metres(numbers) -> float | None:
    """The real length of the bar: the last number, in metres."""
    found = re.findall(r"\d+(?:\.\d+)?", numbers)
    if not found:
        return None
    last = float(found[-1])
    if "m" in numbers.lower():
        return last
    if last >= 1000:  # no unit printed, but too long to be feet
        return last/1000
    return last*FOOT


def read_sheet(path) -> tuple[str, float | None]:
    """The sheet's name and its scale in metres per point, if it has a bar."""
    pdf = pdfium.PdfDocument(path)
    page = pdf[0]
    bar, sideways = sheet_bar(page)
    if not bar:
        return path.stem, None
    metres = bar_metres(read_numbers(bar_picture(page, bar, sideways)))
    return path.stem, metres and metres/(bar[-1].right-bar[0].left)


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        scales = dict(pool.map(read_sheet, sheet_paths()))
    SCALES.write_text(json.dumps(
        {name: {"metresPerPoint": scale and round(scale, 6), "source": scale and "bar"}
         for name, scale in scales.items()}, indent=1) + "\n")
    print(f"{sum(map(bool, scales.values()))} of {len(scales)} sheets have a scale")
