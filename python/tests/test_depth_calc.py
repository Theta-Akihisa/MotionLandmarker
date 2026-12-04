"""depth.py の純粋な計算（合成した深度マップ）と，深度推定を使えない環境（ML_DEPTH=off，未インストール）の扱い."""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from motionlandmarker import depth as D
from motionlandmarker.detectors import MODE_MULTI, MODE_SINGLE
from motionlandmarker.pipeline import Pipeline

from _synth import F, H, W, plane_depth


# ---------------------------------------------------------------- 胸の平面

@pytest.mark.parametrize("yaw", [0, 30, -45])
@pytest.mark.parametrize("dist", [1.2, 2.5])
def test_torso_geometry_plane(yaw, dist):
    d, pose = plane_depth(yaw, dist)
    t = D.torso_geometry(D.DepthMap(d, F, 0), pose)
    assert t is not None
    assert abs(t.yaw_deg - yaw) < 1.0
    assert abs(t.shoulder_m - 0.4) < 0.01
    assert abs(t.distance_m - dist) < 0.1
    assert t.inliers >= D.MIN_PLANE_PIXELS and t.residual_m < 0.01


def test_torso_geometry_ignores_background_at_shoulder_edge():
    """肩の画素が背景を拾っても，平面から肩を求めるので影響しない."""
    d, pose = plane_depth(20, 2.0)
    d2 = d.copy(); d2[:, : int(pose[12, 0] * W) + 2] = 8.0      # 右肩より左を背景に
    t = D.torso_geometry(D.DepthMap(d2, F, 0), pose)
    assert t is not None and abs(t.yaw_deg - 20) < 2 and abs(t.shoulder_m - 0.4) < 0.02


def test_torso_geometry_unavailable():
    d, pose = plane_depth(0, 2.0)
    p = pose.copy(); p[11, 3] = 0.1                 # 肩が見えない
    assert D.torso_geometry(D.DepthMap(d, F, 0), p) is None
    assert D.torso_geometry(D.DepthMap(np.full_like(d, np.nan), F, 0), pose) is None    # 深度が無い
    assert D.torso_geometry(D.DepthMap(d, F, 0), np.zeros((5, 4))) is None


def test_chest_depth():
    d, pose = plane_depth(0, 2.0)
    assert D.chest_depth(D.DepthMap(d, F, 0), pose) == pytest.approx(2.0, abs=0.01)


# ---------------------------------------------------------------- 人物ごとの切り出しの塗りつぶし

def test_mask_crop():
    dm = np.full((H, W), 6.0, np.float32)          # 背景 6 m
    dm[60:340, 200:300] = 2.5                      # 本人（2.5 m）
    dm[80:340, 280:400] = np.where(dm[80:340, 280:400] == 6.0, 1.5, dm[80:340, 280:400])   # 手前で重なる別人（1.5 m）
    dm[150:200, 300:380] = 1.9                     # 本人の前に伸ばした腕（別人より奥だが本人より手前）
    dm[300:340, 370:400] = 6.0                     # 別人の枠の中の，本人より奥の画素（後ろの背景）
    dmap = D.DepthMap(dm, F, 0)
    own_box = (200 / W, 60 / H, 100 / W, 280 / H)
    other_box = (280 / W, 80 / H, 120 / W, 260 / H)
    crop = (150, 40, 420, 350)
    out = (crop[2] - crop[0], crop[3] - crop[1])
    m = D.mask_crop(dmap, crop, (W, H), (own_box, 2.5), [(other_box, 1.5)], out)
    assert m.shape == (out[1], out[0])

    def at(x, y):
        return bool(m[y - crop[1], x - crop[0]])
    assert not at(160, 50)      # 他の人の枠の外（背景でも塗らない）
    assert not at(250, 200)     # 本人
    assert not at(340, 170)     # 前に伸ばした腕
    assert at(330, 250)         # 手前で重なる別人
    assert at(390, 325)         # 別人の枠の中の奥の背景
    # 深度の無い画素は塗らない
    nan = D.DepthMap(np.full((H, W), np.nan, np.float32), F, 0)
    assert not D.mask_crop(nan, crop, (W, H), (own_box, 2.5), [(other_box, 1.5)], out).any()
    # 他の人がいなければ何も塗らない
    assert not D.mask_crop(dmap, crop, (W, H), (own_box, 2.5), [], out).any()


def test_mask_crop_other_behind_not_occluder():
    """別の人が後ろにいる（手前ではない）なら，その人の体は「奥」の判定だけで塗る（帯では塗らない）."""
    dm = np.full((H, W), 2.6, np.float32)          # 別の人：本人（2.5 m）とほぼ同じ距離
    dmap = D.DepthMap(dm, F, 0)
    m = D.mask_crop(dmap, (0, 0, W, H), (W, H), ((0.0, 0.0, 0.5, 1.0), 2.5), [((0.5, 0.0, 0.5, 1.0), 2.6)], (W, H))
    assert not m.any()


# ---------------------------------------------------------------- 1 人モードの後ろの人の塗りつぶし

def _behind_scene():
    dm = np.full((H, W), 8.0, np.float32)        # 背景 8 m
    dm[100:360, 260:380] = 2.0                   # 本人 2 m
    dm[150:360, 40:120] = 4.0                    # 後ろを通る人 4 m（本人の枠の外）
    dm[150:200, 380:470] = 1.4                   # 本人の前に伸ばした腕（手前）
    dm[0:20, 0:20] = np.nan
    pose = np.zeros((33, 4)); pose[:, 3] = 1
    pose[:, 0] = 320 / W; pose[:, 1] = 230 / H
    pose[11, :2] = 350 / W, 120 / H; pose[12, :2] = 290 / W, 120 / H
    return D.DepthMap(dm, F, 0), pose


def test_mask_behind():
    dm, pose = _behind_scene()
    m = D.mask_behind(dm, pose, np.array([[460 / W, 175 / H]]), (W, H))
    assert m[250, 80]           # 後ろの人
    assert not m[250, 320]      # 本人
    assert not m[175, 420]      # 前に伸ばした腕
    assert m[60, 30]            # 遠くの背景
    assert not m[60, 250]       # 本人のまわり（手が届く範囲）は塗らない
    assert not m[5, 5]          # 深度の無い画素
    assert D.chest_depth(dm, pose) == 2.0


def test_mask_behind_unavailable_and_size():
    dm, pose = _behind_scene()
    p2 = pose.copy(); p2[11, 3] = 0
    assert D.mask_behind(dm, p2, None, (W, H)) is None
    assert D.mask_behind(dm, pose, None, (320, 180)).shape == (180, 320)


# ---------------------------------------------------------------- 小物

def test_depth_map_helpers():
    d = np.full((H, W), 3.0, np.float32); d[:, : W // 2] = np.nan
    dm = D.DepthMap(d, F, 7)
    assert dm.size == (W, H)
    assert dm.region((0.5, 0.0, 0.5, 1.0)).shape == (H, W // 2)
    assert dm.person_depth((0.5, 0.0, 0.5, 1.0)) == 3.0
    assert dm.person_depth((0.0, 0.0, 0.2, 1.0)) is None
    P = dm.backproject(np.array([W / 2, W / 2 + F]), np.array([H / 2, H / 2]), np.array([2.0, 2.0]))
    assert np.allclose(P, [[0, 0, 2], [2, 0, 2]])


def test_clean():
    c = D._clean(np.array([[1.0, 0.0, -1.0, np.inf, 60.0, np.nan]]))
    assert c[0, 0] == 1.0 and np.isnan(c[0, 1:]).all() and c.dtype == np.float32


def test_crops_overlap():
    assert not D.crops_overlap([])
    assert not D.crops_overlap([(0.1, 0.1, 0.1, 0.3)])
    assert not D.crops_overlap([(0.0, 0.1, 0.1, 0.3), (0.6, 0.1, 0.1, 0.3)])
    assert D.crops_overlap([(0.1, 0.1, 0.1, 0.3), (0.21, 0.1, 0.1, 0.3)])      # 余白の中に入る
    assert D.crops_overlap([(0.1, 0.1, 0.2, 0.3), (0.15, 0.1, 0.2, 0.3)])      # 枠どうしが重なる


def test_colorize():
    """近い = 赤寄り，遠い = 青寄り，NaN = 灰色．範囲は有効な画素の 2〜98 パーセンタイル."""
    d = np.tile(np.linspace(1.0, 6.0, 100, dtype=np.float32), (20, 1)); d[:, 50:55] = np.nan
    v = D.colorize(D.DepthMap(d, 500.0, 7))
    assert v.image.shape == (20, 100, 3) and v.image.dtype == np.uint8 and v.timestamp_ms == 7
    near, far, nan = v.image[10, 2], v.image[10, 97], v.image[10, 52]
    assert near[2] > near[0] and far[0] > far[2]
    assert tuple(nan) == D.INVALID_COLOR
    assert 1.0 <= v.near < 1.3 and 5.7 < v.far <= 6.0
    assert D.colorize(D.DepthMap(np.full((5, 5), np.nan, np.float32), F, 0)) is None
    flat = D.colorize(D.DepthMap(np.full((10, 10), 2.0, np.float32), F, 0))     # 一様でも割り算しない
    assert flat is not None and flat.far > flat.near


def test_gpu_lock_is_noop_off_mps():
    import contextlib
    assert isinstance(D.gpu_lock("cpu"), contextlib.nullcontext)
    assert isinstance(D.gpu_lock("cuda:0"), contextlib.nullcontext)


# ---------------------------------------------------------------- 使えない環境

@pytest.mark.parametrize("value", ["off", "0", "false", "no", "OFF", " Off "])
def test_ml_depth_off_disables(monkeypatch, value):
    monkeypatch.setenv("ML_DEPTH", value)
    assert D.disabled_by_env()
    assert not D.available()
    assert "ML_DEPTH" in D.unavailable_reason()
    for mode in (MODE_SINGLE, MODE_MULTI):
        p = Pipeline(mode)
        p.set_depth(True)
        assert not p.depth_enabled          # 入っていてもオンにならない
        assert p.depth_status == ""
        p.close()


@pytest.mark.parametrize("value", ["", "on", "1", "true"])
def test_ml_depth_other_values_do_not_disable(monkeypatch, value):
    monkeypatch.setenv("ML_DEPTH", value)
    assert not D.disabled_by_env()


def test_ml_depth_off_rejects_cli_depth(monkeypatch, tmp_path, capsys):
    """ML_DEPTH=off なら import --depth はエラー（2）で，何も処理しない（動画も開かない）."""
    from motionlandmarker.__main__ import main
    monkeypatch.setenv("ML_DEPTH", "off")
    out = tmp_path / "out"
    for extra in ([], ["--multi"]):
        assert main(["import", str(tmp_path / "missing.mp4"), str(out), "--depth", *extra]) == 2
    assert "ML_DEPTH" in capsys.readouterr().err
    assert not out.exists()


def test_not_installed(monkeypatch):
    orig = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "depth_pro_2" else orig(name, *a))
    assert "depth_pro_2" in D.unavailable_reason()
    p = Pipeline(MODE_SINGLE)
    p.set_depth(True)
    assert not p.depth_enabled
    p.close()


class _GatedModel:
    """DepthModel の偽物．estimate は release() されるまで止まる．焦点距離は本物と同じく，無ければ推定して覚える
    （カメラ i のフレームの焦点距離は 100 * i．覚えていればそれを使う）."""
    instances: list["_GatedModel"] = []

    def __init__(self, *a, **k):
        import threading
        self.device = "cpu"
        self.f_px_full = self.full_width = None
        self.calls = []                 # (カメラ, 推定の前に覚えていた焦点距離)
        self.started = threading.Semaphore(0)
        self.go = threading.Semaphore(0)
        _GatedModel.instances.append(self)

    def estimate(self, bgr, ts):
        cam = int(bgr[0, 0, 0])
        self.calls.append((cam, self.f_px_full))
        self.started.release()
        assert self.go.acquire(timeout=10)
        if self.f_px_full is None:
            self.f_px_full, self.full_width = 100.0 * cam, bgr.shape[1]
        return D.DepthMap(np.ones((4, 4), np.float32), self.f_px_full, ts)


def _frame(cam):
    return np.full((4, 4, 3), cam, np.uint8)


@pytest.fixture
def gated(monkeypatch):
    import time
    _GatedModel.instances.clear()
    monkeypatch.setattr(D, "DepthModel", _GatedModel)
    e = D.DepthEstimator()
    e.interval_ms = 0
    t0 = time.monotonic()
    while not _GatedModel.instances and time.monotonic() - t0 < 10:
        time.sleep(0.01)
    m = _GatedModel.instances[0]

    def run(cam, ts):
        """カメラ cam のフレームを送り，推定を 1 回終わらせる."""
        e.submit(_frame(cam), ts)
        assert m.started.acquire(timeout=10)
        m.go.release()

    def wait(cond):
        t0 = time.monotonic()
        while not cond() and time.monotonic() - t0 < 10:
            time.sleep(0.01)
        return cond()

    yield e, m, run, wait
    m.go.release(10)
    e.close(5)


def test_depth_estimator_reset_drops_pending_and_latest(gated):
    """カメラの切り替え：前のカメラの深度マップと待っているフレームを捨てる."""
    e, m, run, wait = gated
    run(1, 0)
    assert wait(lambda: e.latest_any() is not None and e.latest_any().timestamp_ms == 0)
    e.submit(_frame(1), 33)              # 推定中のフレームの後ろで待つ
    assert m.started.acquire(timeout=10)
    e.submit(_frame(1), 66)
    e.reset_focal()
    assert e.latest_any() is None and e.latest(66) is None and e._pending is None
    m.go.release()                       # 推定中だった前のカメラのフレーム（33）
    run(2, 100)
    assert wait(lambda: e.latest_any() is not None)
    assert e.latest_any().timestamp_ms == 100 and [c for c, _ in m.calls] == [1, 1, 2]   # 66 は推定しない


def test_depth_estimator_discards_result_of_estimate_in_progress(gated):
    """推定中にカメラを切り替えたら，その（前のカメラのフレームの）結果は使わない．焦点距離は次の推定で覚え直す."""
    e, m, run, wait = gated
    e.submit(_frame(1), 0)
    assert m.started.acquire(timeout=10)
    e.reset_focal()
    m.go.release()
    run(2, 33)
    assert wait(lambda: e.latest_any() is not None)
    d = e.latest_any()
    assert d.timestamp_ms == 33 and d.f_px == 200.0
    assert m.calls == [(1, None), (2, None)]


def test_depth_estimator_forgets_focal_despite_stale_frame(gated):
    """切り替えの後に前のカメラのフレームが 1 枚届いても，次の推定でも焦点距離を覚え直す．3 回目からは使い回す."""
    e, m, run, wait = gated
    run(1, 0)
    assert wait(lambda: e.latest_any() is not None)
    e.reset_focal()
    run(1, 33)       # 切り替えの前に取り込んだ前のカメラのフレーム
    run(2, 66)
    run(2, 100)
    assert wait(lambda: e.latest_any() is not None and e.latest_any().timestamp_ms == 100)
    assert m.calls == [(1, None), (1, None), (2, None), (2, 200.0)]
    assert e.latest_any().f_px == 200.0


def test_pipeline_camera_change_clears_held_geometry_and_view(monkeypatch):
    """Pipeline.reset_depth_focal は待たずに印を立て，推論のスレッドが次のフレームで距離・肩幅と深度の画像を捨てる."""
    p = Pipeline(MODE_SINGLE)
    resets, cleared = [], []

    class A:
        def reset_focal(self):
            resets.append(1)
    p._depth_async = A()
    monkeypatch.setattr(p.detector, "clear_geometry", lambda: cleared.append(1))
    p._depth_view = D.DepthView(None)
    p.reset_depth_focal()
    assert resets == [1] and cleared == [] and p._depth_view is not None
    p._depth_async = None
    p.depth_enabled = False
    p._depth_for(np.zeros((4, 4, 3), np.uint8), 0)
    assert cleared and p._depth_view is None and not p._camera_changed
    p.close()


def test_pipeline_does_not_submit_first_frame_after_camera_change(monkeypatch):
    """カメラの切り替えの直後のフレーム（前のカメラのものかもしれない）は深度推定に送らず，次のフレームから送る."""
    p = Pipeline(MODE_SINGLE)
    submitted, resets = [], []

    class A:
        interval_ms = 0

        def submit(self, bgr, ts):
            submitted.append(ts)

        def latest(self, now):
            return None

        def reset_focal(self):
            resets.append(1)
    monkeypatch.setattr(D, "enable_gpu_lock", lambda: None)
    p._depth_async = A()
    p.depth_enabled = True
    img = np.zeros((4, 4, 3), np.uint8)
    p._depth_for(img, 0)
    p.reset_depth_focal()
    p._depth_for(img, 1000)
    p._depth_for(img, 2000)
    assert submitted == [0, 2000] and resets == [1]
    p._depth_async = None
    p.depth_enabled = False
    p.close()


def test_pipeline_frame_consuming_camera_change_gets_no_depth(monkeypatch):
    """切り替えの印を消費したフレームでは，まだ捨てられていない前のカメラの深度マップ（latest()）を使わない."""
    p = Pipeline(MODE_SINGLE)
    old = object()

    class A:
        interval_ms = 0

        def submit(self, bgr, ts):
            pass

        def latest(self, now):
            return old     # reset_focal がまだ呼ばれていない（前のカメラの深度マップが残っている）

        def reset_focal(self):
            pass
    monkeypatch.setattr(D, "enable_gpu_lock", lambda: None)
    p._depth_async = A()
    p.depth_enabled = True
    img = np.zeros((4, 4, 3), np.uint8)
    p._camera_changed = True       # reset_depth_focal が印を立て，reset_focal を呼ぶ前
    assert p._depth_for(img, 1000) is None
    assert p._depth_for(img, 2000) is old
    p._depth_async = None
    p.depth_enabled = False
    p.close()
