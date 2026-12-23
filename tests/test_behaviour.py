"""Pictures with a known answer, and the things the README says to watch for."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from parallax_masks import CENTERED, MASKS, ask, load, sheet, spread
from parallax_masks.cli import main
from parallax_masks.masks import smooth


def patches(*colors):
    return np.concatenate([np.full((120, 120, 3), c, np.uint8) for c in colors], axis=1)


@pytest.mark.parametrize("a, b, runs", [((100, -9), (100, 300), 90), ((-9, 100), (300, 100), 0),
                                        ((0, 200), (200, 0), 45), ((0, 0), (200, 200), 135)])
def test_direction_of_a_line(a, b, runs):
    img = np.full((200, 200, 3), 230, np.uint8)
    cv2.line(img, a, b, (20, 20, 20), 9)
    got = ask(img, "edge_direction")["edge_direction"].values
    assert min(abs(got["main_direction"] - runs), 180 - abs(got["main_direction"] - runs)) < 1
    assert got["agreement"] > 0.95


def test_light_center_is_the_light_square():
    img = np.full((200, 400, 3), 40, np.uint8)
    img[50:150, 200:400] = 220  # exactly a quarter of the picture, centered at (0.75, 0.5)
    x, y = ask(img, "light")["light"].center
    assert abs(x - 0.75) < 0.01 and abs(y - 0.5) < 0.01


def test_smoothing_keeps_a_strong_edge():
    step = np.zeros((64, 64), np.float32)
    step[:, 32:] = 0.8
    assert smooth(step)[32, 32] - smooth(step)[32, 31] > 0.79
    blurred = smooth(step, contrast=30.0)  # the notebook's setting
    assert blurred[32, 32] - blurred[32, 31] < 0.3


def test_blue_cone_prefers_white_to_blue():
    f = ask(patches((255, 255, 255), (40, 70, 200), (0, 0, 0)), "blue_cone")["blue_cone"].field
    assert f[60, 60] > f[60, 180] > 0


def test_blobs_ignore_dark_patches():
    img = np.full((200, 400, 3), 128, np.uint8)
    cv2.circle(img, (100, 100), 8, (255, 255, 255), -1)
    cv2.circle(img, (300, 100), 8, (0, 0, 0), -1)
    f = ask(img, "blobs")["blobs"].field
    assert f[100, 100] > 0.5 and f[100, 300] == 0


def test_edge_grid_repeats_edges():
    r = ask(load("examples/milkmaid.jpg", 256), ["edges", "edge_grid"])
    assert r["edges"].center == r["edge_grid"].center and "edge_grid" not in CENTERED


@pytest.mark.parametrize("tone", [0, 128, 255])
def test_a_blank_picture_has_no_center(tone):
    readings = ask(np.full((64, 80, 3), tone, np.uint8), MASKS)
    assert all(r.center is None for r in readings.values())
    assert spread(readings) is None
    json.dumps({k: r.values for k, r in readings.items()}, allow_nan=False)
    sheet(np.full((64, 80, 3), tone, np.uint8), readings)


def test_combined_runs_only_by_name():
    img = load("examples/milkmaid.jpg", 256)
    assert "combined" not in ask(img)
    assert ask(img, "combined")["combined"].center


def test_same_picture_same_answer():
    img = load("examples/milkmaid.jpg", 256)
    a, b = ask(img, MASKS), ask(img, MASKS)
    assert all(a[k].center == b[k].center and a[k].values == b[k].values for k in MASKS)


def test_transparent_areas_are_white(tmp_path):
    img = np.zeros((40, 40, 4), np.uint8)
    img[:, 20:] = (0, 0, 255, 255)
    cv2.imwrite(str(tmp_path / "t.png"), img)
    got = load(tmp_path / "t.png", None)
    assert got[5, 5].tolist() == [255, 255, 255] and got[5, 35].tolist() == [255, 0, 0]


def test_command(tmp_path, monkeypatch, capsys):
    picture = str(Path("examples/milkmaid.jpg").resolve())
    monkeypatch.chdir(tmp_path)
    assert main([picture, "--size", "256", "--json", "n.json"]) == 0
    assert (tmp_path / "milkmaid_masks.png").stat().st_size > 10_000
    assert json.loads((tmp_path / "n.json").read_text())["spread"]["masks"] == 13
    assert main(["missing.jpg"]) == 1
    (tmp_path / "bad.jpg").write_text("not a picture")
    assert main(["bad.jpg"]) == 1
    assert main([picture, "-m", "nope"]) == 1
    assert "no such mask" in capsys.readouterr().err
