"""Apple Depth Pro 2 を読むテスト（uv sync --extra depth が必要．重みは初回に自動でダウンロードされる）．bus.jpg を使う."""
from __future__ import annotations

import time

import numpy as np
import pytest

from motionlandmarker import depth as D
from motionlandmarker.detectors import MODE_MULTI, MODE_OVERLAY, MODE_SINGLE
from motionlandmarker.pipeline import Pipeline

from conftest import pump

pytestmark = pytest.mark.depth


@pytest.fixture(autouse=True)
def _need_depth():
    pytest.importorskip("depth_pro_2")
    assert D.available(), D.unavailable_reason()


@pytest.fixture(scope="module")
def depth_model():
    pytest.importorskip("depth_pro_2")
    return D.DepthModel()


def test_depth_model_estimate(depth_model, bus_frames):
    f = bus_frames[0]
    dm = depth_model.estimate(f, 123)
    assert dm.timestamp_ms == 123
    assert dm.size == (D.DEPTH_WIDTH, round(f.shape[0] * D.DEPTH_WIDTH / f.shape[1]))
    ok = np.isfinite(dm.depth)
    assert ok.mean() > 0.5
    assert 0.3 < float(np.median(dm.depth[ok])) < D.MAX_DEPTH_M
    assert dm.f_px > 0 and depth_model.f_px_full == pytest.approx(dm.f_px * f.shape[1] / D.DEPTH_WIDTH)
    # 2 回目は焦点距離を使い回す
    dm2 = depth_model.estimate(bus_frames[1], 124)
    assert dm2.f_px == pytest.approx(dm.f_px)
    v = D.colorize(dm)
    assert v is not None and v.image.shape[:2] == dm.depth.shape and v.near < v.far


@pytest.mark.models
def test_pipeline_depth_view_only_in_single_mode(bus_frames):
    """1 人モードで深度をオンにすると深度の画像（depth_view）が出る．オフでは出ず，複数人モードには出さない．
    人物の距離と肩幅が取れる（全モード）."""
    pytest.importorskip("ultralytics")
    pipe = Pipeline(MODE_SINGLE)
    pipe.depth_sync = True
    try:
        r0 = pipe.process(bus_frames[0], 0)
        assert r0.depth_view is None and r0.frame.person.distance_m is None
        pipe.set_depth(True)
        assert pipe.depth_enabled
        res = None
        for i, f in enumerate(bus_frames[1:4]):
            res = pipe.process(f, (i + 1) * 33)
        assert res.depth_view is not None and res.depth_view.image is not None
        assert res.depth_view.image.shape[1] == D.DEPTH_WIDTH and res.depth_view.near < res.depth_view.far
        assert pipe.depth_used
        p = res.frame.person
        assert p.distance_m is not None and 0.3 < p.distance_m < 30
        pipe.set_depth(False)
        r2 = pipe.process(bus_frames[5], 200)
        assert r2.depth_view is None and r2.frame.person.distance_m is None     # 覚えている距離も捨てる
    finally:
        pipe.close()
    for mode in (MODE_MULTI, MODE_OVERLAY):
        pm = Pipeline(mode)
        pm.depth_sync = True
        pm.set_depth(True)
        try:
            for i, f in enumerate(bus_frames[:3]):
                rm = pm.process(f, i * 33)
            assert rm.depth_view is None
            dists = [p.distance_m for p in rm.frame.numbered_people()]
            assert any(d is not None for d in dists), dists
            if mode == MODE_MULTI:
                assert {t.slot: t.distance_m for t in rm.tiles} == {p.slot: p.distance_m for p in rm.frame.numbered_people()}
        finally:
            pm.close()


@pytest.mark.models
def test_async_depth_does_not_block(bus_frames):
    """カメラ映像（別スレッドの推定）：オンにした直後（モデルの読み込み中）もフレームの処理が止まらず，
    推定が届くと距離が出る．オフにするとスレッドを止めて距離を消す."""
    pytest.importorskip("ultralytics")
    pipe = Pipeline(MODE_MULTI)
    try:
        for i in range(5):
            pipe.process(bus_frames[i % len(bus_frames)], i * 40)
        pipe.set_depth(True)
        assert pipe.depth_status == "深度：準備中"
        lat, got_depth, t0 = [], False, time.monotonic()
        ts = 1000
        while time.monotonic() - t0 < 180:
            t = time.monotonic()
            r = pipe.process(bus_frames[ts // 40 % len(bus_frames)], ts)
            lat.append(time.monotonic() - t)
            ts += 40
            if pipe._depth_async is not None and pipe._depth_async.last_ms:
                if any(p.distance_m is not None for p in r.frame.numbered_people()):
                    got_depth = True
                    break
            time.sleep(0.01)
        assert pipe._depth_async is not None and pipe._depth_async.error is None
        assert got_depth, "深度推定の結果が届かない"
        assert pipe.depth_status.startswith("深度 ") and pipe.depth_status.endswith(" ms")
        # 読み込み中もフレームの処理は止まらない（1 フレームの処理がモデルの読み込みを待たない）
        assert max(lat) < 5.0, max(lat)
        pipe.set_depth(False)
        r = pipe.process(bus_frames[0], ts + 40)
        assert pipe._depth_async is None
        assert all(p.distance_m is None for p in r.frame.numbered_people())
    finally:
        pipe.close()


@pytest.mark.models
def test_multi_distances_on_tiles_in_window(make_window, bus_frames, qapp):
    """複数人モードの深度の結果を画面に渡すと，タイルの見出しに距離が出る（ウィンドウ自体はモデルを読まない）."""
    pytest.importorskip("ultralytics")
    pipe = Pipeline(MODE_MULTI)
    pipe.depth_sync = True
    pipe.set_depth(True)
    try:
        for i, f in enumerate(bus_frames[:3]):
            res = pipe.process(f, i * 33)
    finally:
        pipe.close()
    w = make_window()
    w._on_mode_changed(MODE_MULTI)
    w._on_result(res)
    pump(qapp, 0.05)
    expected = {p.slot: p.distance_m for p in res.frame.numbered_people() if p.distance_m is not None}
    assert expected and w.video._distances == expected
    assert w.video.badge_depth is None            # 1 人のバッジは出さない
