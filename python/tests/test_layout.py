"""タイルの並べ方（tile_grid / VideoView），切り出し（crop_rect / person_tiles），人物番号（SlotAssigner）."""
from __future__ import annotations

import numpy as np
import pytest

from motionlandmarker import renderer
from motionlandmarker.depth import DepthView
from motionlandmarker.detectors import SlotAssigner
from motionlandmarker.renderer import Tile

from _synth import people


# ---------------------------------------------------------------- tile_grid

@pytest.mark.parametrize("count, rows, cols", [(0, 1, 1), (1, 1, 1), (2, 1, 2), (3, 1, 3), (4, 1, 4), (5, 2, 3), (6, 2, 3)])
def test_tile_grid(count, rows, cols):
    from motionlandmarker.gui.video_view import tile_grid
    r, c, cells = tile_grid(count)
    assert (r, c) == (rows, cols)
    assert len(cells) == max(1, count)
    assert cells[0] == (0, 0)                       # 全体映像は左上
    assert len(set(cells)) == len(cells)
    # 左から右・上から下
    assert cells == sorted(cells)
    if count == 6:
        assert cells[-1] == (1, 2)                  # 5 人目は右下


@pytest.fixture
def view(qapp):
    from motionlandmarker.gui.video_view import VideoView
    v = VideoView()
    v.resize(1200, 400)
    yield v
    v.deleteLater()


def _tile(slot):
    return Tile(slot, (0.1 * slot, 0.1, 0.1, 0.5), np.zeros((36, 27, 3), np.uint8))


def test_video_view_tiles(view):
    img = np.zeros((72, 128, 3), np.uint8)
    assert view.tile_count == 0
    view.set_bgr(img)
    assert view.tile_count == 1 and view.tile_slots == []
    # 1 人目と 3 人目だけ見えていれば 2 は空きの枠として残す
    view.set_tiles(img, [_tile(1), _tile(3)])
    assert view.tile_slots == [1, 2, 3] and view.tile_count == 4
    rects = view.tile_rects()
    assert len(rects) == 4 and len({r.y() for r in rects}) == 1           # 横 1 列
    assert [r.x() for r in rects] == sorted(r.x() for r in rects)
    # 5 人目まで → 2×3
    view.set_tiles(img, [_tile(s) for s in (1, 5)])
    assert view.tile_count == 6
    rects = view.tile_rects()
    assert len({r.y() for r in rects}) == 2 and len({r.x() for r in rects}) == 3
    # 枠どうしは重ならず，表示域に収まる
    for i, a in enumerate(rects):
        assert a.right() < view.width() and a.bottom() < view.height()
        for b in rects[i + 1:]:
            assert not a.intersects(b)
    # 映像が無ければタイルも出さない
    view.set_tiles(None, [_tile(1)])
    assert view.tile_count == 0


def test_video_view_overlay_and_depth(view):
    img = np.zeros((72, 128, 3), np.uint8)
    ov = renderer.Overlay(np.zeros((48, 64, 3), np.uint8), 1, [])
    view.set_tiles(img, [Tile(1, (0.1, 0.1, 0.2, 0.5), None), Tile(2, (0.5, 0.1, 0.2, 0.5), None, 2.3)], ov)
    assert view.tile_count == 2                     # 全体映像＋重ね合わせ
    assert view._distances == {2: 2.3}
    view.set_tiles(img, [], depth_view=DepthView(None))
    assert view.tile_count == 2 and view._depth_view[1] == "深度"      # 推定中でもマスは出す
    view.set_tiles(img, [], depth_view=DepthView(np.zeros((36, 64, 3), np.uint8), 1.2, 4.5))
    assert view.tile_count == 2 and "近 1.2 m" in view._depth_view[1] and "遠 4.5 m" in view._depth_view[1]
    view.set_tiles(img, [])
    assert view.tile_count == 1


def test_video_view_tile_aspects(view):
    a = view.tile_aspects()
    assert sorted(a) == [2, 3, 4, 5, 6]
    assert all(0.2 <= v <= 5.0 for v in a.values())
    assert a[2] > a[3] > a[4]                        # 横 1 列ではマスが増えるほど縦長


# ---------------------------------------------------------------- 切り出し

@pytest.mark.parametrize("aspect", [0.5, 0.75, 1.0, 1.6])
@pytest.mark.parametrize("bbox", [(0.4, 0.2, 0.1, 0.6), (0.1, 0.3, 0.5, 0.2), (0.9, 0.9, 0.3, 0.3)])
def test_crop_rect_keeps_center_and_aspect(aspect, bbox):
    size = (1280, 720)
    x1, y1, x2, y2 = renderer.crop_rect(bbox, size, aspect)
    assert (x2 - x1) / (y2 - y1) == pytest.approx(aspect, rel=0.02)
    cx, cy = (bbox[0] + bbox[2] / 2) * size[0], (bbox[1] + bbox[3] / 2) * size[1]
    assert abs((x1 + x2) / 2 - cx) <= 1 and abs((y1 + y2) / 2 - cy) <= 1
    # 枠（余白つき）を含む
    assert x1 <= bbox[0] * size[0] and x2 >= (bbox[0] + bbox[2]) * size[0]
    assert y1 <= bbox[1] * size[1] and y2 >= (bbox[1] + bbox[3]) * size[1]


def test_crop_rect_too_small():
    assert renderer.crop_rect((0.5, 0.5, 0.001, 0.001), (1280, 720)) is None


@pytest.mark.parametrize("style", ["raw", "skeleton", "overlay"])
def test_person_tiles(style):
    ppl = people(3)
    ppl[1].slot = 0                                  # 番号の無い人は出さない
    ppl[2].slot = 5
    ppl.append(people(1)[0]); ppl[-1].slot = 2; ppl[-1].bbox = None    # 枠の無い人も出さない
    bg = np.full((720, 1280, 3), 90, np.uint8)
    tiles = renderer.person_tiles(list(reversed(ppl)), bg, (1280, 720), style, aspect=0.8)
    assert [t.slot for t in tiles] == [1, 5]          # 番号順
    for t in tiles:
        assert t.image.shape == (renderer.TILE_HEIGHT, round(renderer.TILE_HEIGHT * 0.8), 3)
    # raw は切り出しだけ．overlay は同じ切り出しに骨格を描き，skeleton はスケッチ背景に骨格を描く
    import cv2
    for t in tiles:
        rect = renderer.crop_rect(t.bbox, (1280, 720), 0.8)
        crop = cv2.resize(renderer._crop(bg, rect, (0, 0, 0)), t.image.shape[1::-1], interpolation=cv2.INTER_AREA)
        if style == "raw":
            assert np.array_equal(t.image, crop)
        elif style == "overlay":
            assert not np.array_equal(t.image, crop)
        else:
            assert not (t.image == t.image[0, 0]).all()


# ---------------------------------------------------------------- SlotAssigner

def test_slots_smallest_free_and_stable():
    a = SlotAssigner(max_slots=3)
    assert a.update([10, 11]) == {10: 1, 11: 2}
    assert a.update([11, 10]) == {11: 2, 10: 1}       # 並びが変わっても同じ番号
    assert a.update([11]) == {11: 2}                  # 10 が見えない
    assert a.update([12, 11]) == {12: 3, 11: 2}       # 1 は 10 のために予約したまま
    assert a.update([10, 11, 12]) == {10: 1, 11: 2, 12: 3}   # 戻れば同じ番号


def test_slots_released_after_hold():
    a = SlotAssigner(max_slots=3)
    a.update([10, 11])
    for _ in range(SlotAssigner.HOLD_FRAMES + 1):
        a.update([11])
    assert a.update([12, 11]) == {12: 1, 11: 2}       # 予約期間を過ぎた番号は空きに戻る


def test_slots_full_takes_longest_idle_never_visible():
    a = SlotAssigner(max_slots=2)
    a.update([1, 2])
    a.update([2])                                    # 1 が先に見えなくなる
    a.update([])                                     # 2 も見えない
    assert a.update([3]) == {3: 1}                   # 最も長く見えていない 1 の番号を譲り受ける
    a2 = SlotAssigner(max_slots=2)
    a2.update([1, 2])
    assert a2.update([1, 2, 3]) == {1: 1, 2: 2}      # 映っている人の番号は奪わない（3 は番号なし）


def test_slots_temporary_ids_not_reserved():
    a = SlotAssigner(max_slots=3)
    assert a.update([-1, 10]) == {-1: 1, 10: 2}
    assert a.update([10, 11]) == {10: 2, 11: 1}       # 仮 ID の番号はすぐ空く


def test_slots_new_track_id_is_new_person():
    a = SlotAssigner(max_slots=3)
    a.update([10])
    assert a.update([20]) == {20: 2}                 # 同じ人でも ID が変われば別の番号（1 は 10 の予約）
