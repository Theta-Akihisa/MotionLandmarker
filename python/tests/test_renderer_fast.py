"""描画を速くした部分（塗り，切り出し）が前の実装とビット単位で同じ画像を作る."""
from __future__ import annotations

import numpy as np
import pytest

import motionlandmarker.renderer as R
from _synth import multi_frame, people


def _old_filled(h, w, color):
    img = np.empty((h, w, 3), np.uint8)
    img[:] = color
    return img


@pytest.mark.parametrize("size", [(1, 1), (1, 7), (5, 1), (480, 360), (1280, 720), (1542, 868), (641, 361)])
@pytest.mark.parametrize("color", [(0, 0, 0), R._bgr(*R.Palette.sketch_bg), (255, 1, 128)])
def test_filled_matches_assignment(size, color):
    w, h = size
    a = R._filled(h, w, color)
    assert a.dtype == np.uint8 and a.shape == (h, w, 3) and a.flags.c_contiguous
    assert np.array_equal(a, _old_filled(h, w, color))


def _bg(w, h, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), np.uint8)


ASPECT = 16 / 9


@pytest.mark.parametrize("n", [1, 3])
def test_renderer_outputs_unchanged(monkeypatch, n):
    """compose・person_tiles・overlay_view の画像が，前の塗り方（img[:] = 色）と同じ."""
    size = (640, 360)
    frame = multi_frame(people(n, aspect=ASPECT, t=1.0), 0)
    bg = _bg(*size)

    def render():
        out = [R.compose(None, None, size), R.compose(frame, None, size), R.compose(frame, bg, size)]
        for style in ("raw", "skeleton", "overlay"):
            for aspect in (0.75, 1.3):
                out += [t.image for t in R.person_tiles(frame.numbered_people(), bg, size, style, R.ALL, aspect)]
                out += [t.image for t in R.person_tiles(frame.numbered_people(), None, size, style, R.ALL, aspect)]
        for ref in (1, 2):
            out.append(R.overlay_view(frame.numbered_people(), ASPECT, ref, 1.2).image)
        return out

    new = render()
    monkeypatch.setattr(R, "_filled", _old_filled)
    old = render()
    assert len(new) == len(old) > 10
    for a, b in zip(new, old):
        assert a.shape == b.shape and np.array_equal(a, b)


def _old_crop(background, rect, fill):
    x1, y1, x2, y2 = rect
    h, w = background.shape[:2]
    img = np.empty((y2 - y1, x2 - x1, 3), np.uint8)
    img[:] = fill
    sx1, sy1, sx2, sy2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if sx2 > sx1 and sy2 > sy1:
        img[sy1 - y1:sy2 - y1, sx1 - x1:sx2 - x1] = background[sy1:sy2, sx1:sx2]
    return img


RECTS = [(0, 0, 640, 360), (10, 20, 280, 380 - 20), (100, 0, 370, 360), (370, 0, 640, 360),     # 中に収まる
         (-10, 5, 200, 300), (500, 100, 700, 400), (-50, -50, 700, 420), (600, 300, 900, 600),  # はみ出す
         (-300, -300, -100, -10), (700, 0, 900, 200)]                                           # 外


@pytest.mark.parametrize("rect", RECTS)
def test_crop_matches_copy(rect):
    bg = _bg(640, 360, 1)
    before = bg.copy()
    a = R._crop(bg, rect, (0, 0, 0))
    assert np.array_equal(a, _old_crop(bg, rect, (0, 0, 0)))
    assert np.array_equal(bg, before)


def test_person_tiles_crop_unchanged_and_background_untouched(monkeypatch):
    """切り出しを参照にしても，タイルの画像は前（複写）と同じで，元の画像（録画に使う）は書き換わらない．
    切り出しがタイルと同じ大きさ（縮小しない）場合も含む."""
    size = (640, 360)
    bg = _bg(*size, 2)
    before = bg.copy()
    frame = multi_frame(people(3, aspect=ASPECT, t=2.0), 0)
    ps = frame.numbered_people()
    # 縮小しない大きさ（270×360）の切り出しになる枠
    h_norm = R.TILE_HEIGHT / size[1] / (1 + 2 * R.TILE_MARGIN)
    ps[0].bbox = (0.3, (1 - h_norm) / 2, h_norm * size[1] * 0.75 / size[0], h_norm)
    assert R.crop_rect(ps[0].bbox, size, 0.75)[3] - R.crop_rect(ps[0].bbox, size, 0.75)[1] == R.TILE_HEIGHT

    def render():
        return [t.image for style in ("raw", "overlay") for aspect in (0.75, 1.3, 0.5)
                for t in R.person_tiles(ps, bg, size, style, R.ALL, aspect)]
    new = render()
    assert np.array_equal(bg, before)
    monkeypatch.setattr(R, "_crop", _old_crop)
    old = render()
    assert len(new) == len(old) >= 12
    for a, b in zip(new, old):
        assert np.array_equal(a, b)
