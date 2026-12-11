"""Fast deterministic offline tests. No ADK, model, key, or network required."""
import sys
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import canvas_tools as canvas


def test_tools_create_progress(tmp_path):
    canvas.reset_board()
    original = canvas.BOARD.png_bytes()
    canvas.fill_background("#101f42")
    canvas.draw_rectangle(20, 100, 120, 160, "#28485f")
    canvas.draw_ellipse(130, 10, 178, 58, "#ffe19a")
    canvas.draw_line(0, 180, 199, 180, "white", width=4)
    canvas.draw_triangle(35, 40, 20, 70, 50, 70, "#386b57")
    assert canvas.BOARD.png_bytes() != original
    assert canvas.BOARD.total_operations == 5
    path = canvas.BOARD.save_round(tmp_path)
    assert path.name == "round_001.png"
    with Image.open(path) as image:
        assert image.size == (200, 200)
        assert image.format == "PNG"
        assert image.mode == "RGB"
    canvas.draw_ellipse(12, 14, 20, 22, "#ffffff")
    path2 = canvas.BOARD.save_round(tmp_path)
    assert path2.name == "round_002.png"
    assert path2.read_bytes() != path.read_bytes()


def test_coordinate_clamp():
    canvas.reset_board()
    canvas.draw_line(-500, -500, 300, 300, "red", width=999)
    assert canvas.BOARD.total_operations == 1
