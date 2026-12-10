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
