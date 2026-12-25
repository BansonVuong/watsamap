"""Which way north points on every floor plan sheet.

Every sheet has the same compass, turned and resized: a long line from tail to
tip, a thin triangle along its tip end, and a short bar across its tail end.
Saves every sheet's angle to norths.json; a sheet without a compass gets null.

Run: .venv/bin/python floorplans/compass.py
"""
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import atan2, degrees, hypot
from typing import NamedTuple

import pypdfium2 as pdfium

from scale import PDFS, ROOT, sheet_paths
from shapes import Line, Point, straight_lines

NORTHS = ROOT / "floorplans/norths.json"

TOUCH = 0.3        # points two line ends may differ by and still touch
SHORTEST = 15      # points: smaller than any compass
SLACK = 0.01       # how far off each measurement can be, as a share of the needle's length

# The compass's measurements, as shares of the needle's length.
SIDE_ALONG = 0.394   # from the tail to the base of the triangle
SIDE_ACROSS = 0.061  # how wide the triangle's base is
BAR_ALONG = 0.121    # from the tail to the crossbar
BAR_LENGTH = 0.243


class Compass(NamedTuple):
    tail: Point
    tip: Point

    @property
    def north(self) -> float:
        """Degrees clockwise from straight up the page."""
        across, down = self.tip[0]-self.tail[0], self.tip[1]-self.tail[1]
        return degrees(atan2(across, -down)) % 360


def place(point: Point, tail: Point, tip: Point) -> Point:
    """Where a point is, as shares of the needle's length: along it from the tail, and across it."""
    nx, ny = tip[0]-tail[0], tip[1]-tail[1]
    x, y = point[0]-tail[0], point[1]-tail[1]
    square = nx*nx + ny*ny
    return (x*nx + y*ny)/square, (x*ny - y*nx)/square


def close(a: float, b: float) -> bool:
    return abs(a-b) <= SLACK


def find_compasses(lines: list[Line]) -> list[Compass]:
    """Every needle with a triangle at its tip and a crossbar near its tail."""
    ends = defaultdict(list)  # the lines that end in each square point of the page
    for a, b in lines:
        ends[int(a[0]), int(a[1])].append((a, b))
        ends[int(b[0]), int(b[1])].append((b, a))

    def near(x: float, y: float, reach: float) -> list[Line]:
        """The lines that end this close to a spot, starting from that end."""
        return [line for column in range(int(x-reach), int(x+reach)+1)
                for row in range(int(y-reach), int(y+reach)+1)
                for line in ends.get((column, row), ())
                if hypot(line[0][0]-x, line[0][1]-y) <= reach]

    found = set()
    for a, b in lines:
        length = hypot(a[0]-b[0], a[1]-b[1])
        if length < SHORTEST:
            continue
        for tail, tip in ((a, b), (b, a)):
            sides = [place(end, tail, tip) for _, end in near(*tip, TOUCH)]
            if not any(close(along, SIDE_ALONG) and abs(abs(across)-SIDE_ACROSS) < 0.015
                       for along, across in sides):
                continue
            bars = [(place(start, tail, tip), place(end, tail, tip))
                    for start, end in near(*tail, length/4)]
            if any(close(p[0], BAR_ALONG) and close(q[0], BAR_ALONG)
                   and close(abs(p[1]-q[1]), BAR_LENGTH) for p, q in bars):
                found.add(Compass(*(tuple(round(v, 1) for v in end) for end in (tail, tip))))
    return sorted(found)


def read_compass(name: str) -> list[Compass]:
    """Every compass on this sheet: there should be one, or none."""
    pdf = pdfium.PdfDocument(PDFS / f"{name}.pdf")
    return find_compasses(straight_lines(pdf[0]))


if __name__ == "__main__":
    names = [path.stem for path in sheet_paths()]
    with ProcessPoolExecutor(5) as pool:
        compasses = dict(zip(names, pool.map(read_compass, names)))
    NORTHS.write_text(json.dumps(
        {name: round(found[0].north, 1) if len(found) == 1 else None
         for name, found in compasses.items()}, indent=1) + "\n")
    print(f"{sum(len(found) == 1 for found in compasses.values())} of {len(names)} sheets have a compass")
