"""Shared typography, colors, and drawing primitives.

Font selection falls back to the DejaVu files bundled with Matplotlib."""

from pathlib import Path
from PIL import ImageFont
from matplotlib import get_data_path

WIDTH, HEIGHT, FPS = (1920, 1080, 30)

BG = (6, 10, 19)

INK = "#e8edf5"

MUTED = "#91a2b8"

TEAL = "#70ddd0"

GOLD = "#ffbc78"

PINK = "#ec8bab"

PANEL = (10, 17, 29)

FONTROOT = Path("/usr/share/fonts/opentype/urw-base35")

MPL_FONTROOT = Path(get_data_path()) / "fonts" / "ttf"


def font(size, bold=False, mono=False, unicode=False):
    """Prefer the original video fonts, with a bundled Matplotlib fallback."""
    dejavu_name = (
        "DejaVuSansMono.ttf" if mono else "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    )
    preferred = (
        Path("/usr/share/fonts/truetype/dejavu") / dejavu_name
        if mono or unicode
        else FONTROOT / ("NimbusSans-Bold.otf" if bold else "NimbusSans-Regular.otf")
    )
    path = preferred if preferred.is_file() else MPL_FONTROOT / dejavu_name
    return ImageFont.truetype(str(path), size)


F = {n: font(n) for n in [18, 20, 21, 22, 23, 24, 25, 27, 30, 34, 38, 46, 58]}

FB = {n: font(n, True) for n in [20, 22, 24, 30, 38, 58]}

FM = {n: font(n, mono=True) for n in [20, 22, 24, 28, 36, 40]}

FU = {n: font(n, unicode=True) for n in [18, 20, 21, 22, 23, 24, 25, 27, 30, 34, 38, 46, 58]}


def text(draw, xy, value, size=24, color=INK, bold=False, anchor=None, mono=False):
    fonts = FM if mono else FB if bold else F
    chosen = fonts.get(size) or font(size, bold, mono)
    if not mono and any((ord(c) > 127 for c in value)):
        chosen = FU.get(size) or font(size, unicode=True)
    draw.text(xy, value, font=chosen, fill=color, anchor=anchor)


def line(draw, points, color, width=1):
    if len(points) > 1:
        draw.line([tuple(map(float, p)) for p in points], fill=color, width=width)


def circle_dashed(draw, center, radius, color="#445669"):
    box = (center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius)
    for angle in range(0, 360, 15):
        draw.arc(box, angle, angle + 7, fill=color, width=1)
