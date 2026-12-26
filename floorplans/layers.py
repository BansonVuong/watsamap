"""What each shape on a floor plan sheet is, from the layers it was drawn on.

Drafters draw walls on one layer, doors on another, and so on. Some PDFs still
have the layer's name on every shape. The names vary, so the rules below sort
them into a few kinds. Saves every name found to layers.json, by kind, with how
many shapes it has on all the sheets together.

Run: .venv/bin/python floorplans/layers.py
"""
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from ctypes import byref, c_ulong, c_ushort

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

from scale import ROOT, sheet_paths

LAYERS = ROOT / "floorplans/layers.json"

# The first kind with a match wins. \b is the edge of a word, for short names
# that are also found inside longer ones.
KINDS = [(kind, re.compile(pattern)) for kind, pattern in (
    # Not part of the building.
    ("scale", r"SCALE_SE"),
    ("border", r"BORDER|BOARDER|VIEWPORT"),
    ("map", r"SITE|SIDEWALK|\bDRIVE|MAINBUILDING|ROAD|OPENWATER|RAILWAY|\bFENCE?\b|BRIDGEDECK|RETAINING|"
            r"PLAYINGFIELD|VEGETATION|CAMPPLAN|PVMT|PAVEMENT|V-RAIL|C-(BLDG|PARK|PRKG|CURB|STRM|PR_)|SP-STEPS|"
            r"^STEPS|SP-HATCH|BUILDING HATCH|^_HATCH|INTERCONT"),
    ("text", r"TEXT|TXT|TITLE|ROOM[_ ]?N[OA]|ROOMTAG|IDEN|ANNO|NOTE|SYMB|T-SYM|SIGNS?\b|ARROW|\bDIM|BP-PLAN3"),
    # Lines that aren't really there: traced around rooms to measure them, or numbering the columns.
    ("outline", r"GROS|AREA|SP-SPACE|^SPACE|^RM\$?$|COL-GRID|COL-BUB"),
    ("removed", r"DEMO|-DM\b"),
    # Things in the rooms. These come before walls and doors, for names like "toilet partition".
    ("toilets", r"PLUMB|PLEXI|SANR|\bWC|TOILET|SINK|WASHROOM|STALL|PLMB|WASTE|A-FIXTURE|FL-FIXT"),
    ("furniture", r"FURN|I-FU|CHAIR|DESK|TABLE|SEAT|MILLWORK|MLWK|\bMILL\d|CASE|BLEACHER|LOCKER|PEDESTAL|POWERPED|"
                  r"MODESTY|SPCQ|\bMF\b|FS-|FSEQ|KCL|SEAGRAMDR|IRWIN|EQUIP(?!MENT ELEV)|EQPM|EQPT|WHITEBOARD|"
                  r"VENDING|VEHICLE|BACKS|CUSHION|MODULE|T-MATTE|^OBJ|^20\d$|A-GENM|MWORK|\bRADS?\b|RADIATOR"),
    # The building.
    ("elevator", r"ELEV"),
    ("stairs", r"STAIR|\bSTRS|A-STR\b|FIREESCAPE|\bRAMP|\bAES\b|BP-STEPS"),
    ("railing", r"HRAL|HANDRAIL|RAILING"),
    ("door", r"DOOR|\bDR\b|\bDW\b|\bDSW|DJAMB|\bJAMB"),
    ("window", r"WINDOW|\bWIN\b|GLAZ|GLASS|WNDW|\bWD\b|WDW|\bCW\b|\bWW\b|MULL|SILL|WJAMB|METAL|"
               r"VINYL|\bSEAL\d|PLASTIC|SCREW|FASTENERS|ADEPA"),
    ("fill", r"SOLID|PATT|HATCH|HTCH|STRUCTURAL FP|H-EXISTING"),
    ("overhead", r"ABOVE?\b|BELOW|BLW|\bBLV|HIDDEN|HIDE|OVHD|CEILING|CLNG|HEADER|BULKHEAD|BEAM|CANOPY"),
    ("roof", r"ROOF|\bRF\b"),
    ("column", r"\bCOLS?\b(?!-)|COLUMN|COULMN|CULUMN|\bSTRU\d|S-STEEL"),
    ("wall", r"WALL|\bWL|PARTITION|GYP|GWB|STUD\b|STUDS|MASONRY|BRICK|INSUL|X-BUILDING|^DRWG[13]$"),
    ("shaft", r"CHASE|SHAFT"),
)]


def layer_name(shape) -> str | None:
    """The layer the shape was drawn on, or None if the PDF doesn't say."""
    name, size = (c_ushort*256)(), c_ulong()
    for i in range(pdfium_c.FPDFPageObj_CountMarks(shape)):
        mark = pdfium_c.FPDFPageObj_GetMark(shape, i)
        if pdfium_c.FPDFPageObjMark_GetParamStringValue(mark, b"Name", name, 512, byref(size)):
            return bytes(name)[:size.value-2].decode("utf-16-le")  # it ends with an empty character
    return None


def layer_kind(name: str) -> str:
    """What is drawn on the layer: "wall", "door" and so on, or "other"."""
    # A drawing pasted into another one has its name in front: "0220-f2$0$DOOR".
    name = re.split(r"\$0\$|\|", name)[-1].upper()
    return next((kind for kind, pattern in KINDS if pattern.search(name)), "other")


def count_layers(path) -> Counter:
    """How many shapes each layer on the sheet has. Empty if the PDF has no layers."""
    page = pdfium.PdfDocument(path)[0]
    names = Counter(layer_name(shape) for shape in page.get_objects(max_depth=1))
    del names[None]
    return names


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        sheets = list(pool.map(count_layers, sheet_paths()))
    kinds = {}
    for name, count in sum(sheets, Counter()).most_common():
        kinds.setdefault(layer_kind(name), {})[name] = count
    LAYERS.write_text(json.dumps(kinds, indent=1) + "\n")
    print(f"{sum(map(bool, sheets))} of {len(sheets)} sheets have layers")
    for kind, names in sorted(kinds.items(), key=lambda item: -sum(item[1].values())):
        print(f"{kind:10}{len(names):5} names {sum(names.values()):8} shapes   {', '.join(list(names)[:4])}")
