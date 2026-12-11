"""A 200x200 raster canvas and painter-callable pixel drawing tools.

The only drawing authority is the Painter LlmAgent. All API-facing functions
are intentionally small/bounded; the tools do not generate or interpret art.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import io

from PIL import Image, ImageColor, ImageDraw

SIZE = 200
MAX_LINE_WIDTH = 18


def _clamp(value: int) -> int:
    return max(0, min(SIZE - 1, int(value)))


def _color(value: str) -> tuple[int, int, int]:
    try:
        rgb = ImageColor.getrgb(value.strip())
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"Invalid drawing color: {value!r}. Use e.g. '#ffcc66' or 'navy'.") from exc
    if len(rgb) == 4:
        return tuple(rgb[:3])
    return tuple(rgb)


@dataclass
class Board:
    image: Image.Image = field(default_factory=lambda: Image.new("RGB", (SIZE, SIZE), "#16294c"))
    total_operations: int = 0
    operations_since_snapshot: int = 0
    round_number: int = 0

    def _record(self, operation: str) -> dict[str, Any]:
        self.total_operations += 1
        self.operations_since_snapshot += 1
        return {"status": "ok", "operation": operation,
                "canvas_size": [SIZE, SIZE], "total_operations": self.total_operations}

    def png_bytes(self) -> bytes:
        output = io.BytesIO()
        self.image.save(output, format="PNG")
        return output.getvalue()

    def save_round(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        if self.round_number >= 30:
            raise RuntimeError("Maximum of 30 artwork snapshots exceeded")
        self.round_number += 1
        path = folder / f"round_{self.round_number:03d}.png"
        self.image.save(path, format="PNG")
        self.operations_since_snapshot = 0
        return path


# One board for one command-line process / one ADK session.
BOARD = Board()


def reset_board() -> None:
    global BOARD
    BOARD = Board()


def fill_background(color: str) -> dict[str, Any]:
    """Fill all 200x200 pixels with the given color, e.g. '#12233f'."""
    BOARD.image.paste(_color(color), (0, 0, SIZE, SIZE))
    return BOARD._record("fill_background")


def draw_rectangle(x0: int, y0: int, x1: int, y1: int,
                   color: str) -> dict[str, Any]:
    """Draw a SOLID rectangle using upper-left (x0,y0) and lower-right (x1,y1)."""
    a, b = sorted((_clamp(x0), _clamp(x1)))
    c, d = sorted((_clamp(y0), _clamp(y1)))
    ImageDraw.Draw(BOARD.image).rectangle((a, c, b, d), fill=_color(color))
    return BOARD._record("draw_rectangle")


def draw_ellipse(x0: int, y0: int, x1: int, y1: int,
                 color: str) -> dict[str, Any]:
    """Draw a SOLID ellipse/circle inside the bounding box (x0,y0,x1,y1)."""
    a, b = sorted((_clamp(x0), _clamp(x1)))
    c, d = sorted((_clamp(y0), _clamp(y1)))
    ImageDraw.Draw(BOARD.image).ellipse((a, c, b, d), fill=_color(color))
    return BOARD._record("draw_ellipse")


def draw_line(x0: int, y0: int, x1: int, y1: int,
              color: str, width: int = 4) -> dict[str, Any]:
    """Draw a line between two points, using width 1..18 pixels."""
    width = max(1, min(MAX_LINE_WIDTH, int(width)))
    ImageDraw.Draw(BOARD.image).line(
        (_clamp(x0), _clamp(y0), _clamp(x1), _clamp(y1)),
        fill=_color(color), width=width,
    )
    return BOARD._record("draw_line")


def draw_triangle(x0: int, y0: int, x1: int, y1: int,
                  x2: int, y2: int, color: str) -> dict[str, Any]:
    """Draw a SOLID triangle defined by three (x,y) corner points."""
    points = [(_clamp(x0), _clamp(y0)), (_clamp(x1), _clamp(y1)),
              (_clamp(x2), _clamp(y2))]
    ImageDraw.Draw(BOARD.image).polygon(points, fill=_color(color))
    return BOARD._record("draw_triangle")


DRAW_TOOLS = [fill_background, draw_rectangle, draw_ellipse, draw_line, draw_triangle]
