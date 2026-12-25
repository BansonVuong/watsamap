"""Reads the lines drawn in a floor plan PDF."""
from ctypes import byref, c_float

import pypdfium2.raw as pdfium_c

Point = tuple[float, float]  # points (1/72 inch) from the page's top left
Line = tuple[Point, Point]


def corners(shape, page) -> list[Point]:
    """The shape's points, measured from the top left of the page as displayed."""
    matrix, points = shape.get_matrix(), []
    px, py = c_float(), c_float()
    left, bottom, right, top = page.get_mediabox()
    turns = page.get_rotation()//90  # quarter turns clockwise
    for i in range(pdfium_c.FPDFPath_CountSegments(shape)):
        segment = pdfium_c.FPDFPath_GetPathSegment(shape, i)
        pdfium_c.FPDFPathSegment_GetPoint(segment, byref(px), byref(py))
        x, y = matrix.on_point(px.value, py.value)
        x, y, width, height = x-left, top-y, right-left, top-bottom
        for _ in range(turns):
            x, y, width, height = height-y, x, height, width
        points.append((x, y))
    return points


def straight_lines(page) -> list[Line]:
    """Every straight line on the page, one by one, however the PDF groups them."""
    lines = []
    for shape in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_PATH]):
        points = corners(shape, page)
        for i in range(1, len(points)):
            segment = pdfium_c.FPDFPath_GetPathSegment(shape, i)
            # Otherwise the pen was lifted and moved here, or drew a curve.
            if pdfium_c.FPDFPathSegment_GetType(segment) == pdfium_c.FPDF_SEGMENT_LINETO:
                lines.append((points[i-1], points[i]))
    return lines
