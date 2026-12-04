"""推論ワーカーとパイプラインの準備（ダミーのフレーム）．モデルは読まない（検出器は数を数えるだけの偽物）."""
from __future__ import annotations

import numpy as np
import pytest

import motionlandmarker.detectors as det
from motionlandmarker.detectors import MODE_MULTI, MODE_OVERLAY, MODE_SINGLE
from motionlandmarker.landmarks import Person


@pytest.fixture
def fake_detectors(monkeypatch):
    """SingleDetector / MultiDetector を，作った回数と入力のサイズを数える偽物に差し替える."""
    log = {"created": [], "shapes": []}

    def make(kind):
        class Fake:
            accel = ""

            def __init__(self, *a, **k):
                log["created"].append(kind)

            def detect(self, rgb, ts, depth=None):
                log["shapes"].append(rgb.shape[:2])
                return Person(), []

            def close(self):
                pass

            def clear_geometry(self):
                pass

            geometry = {}
        return Fake

    monkeypatch.setattr(det, "SingleDetector", make("single"))
    monkeypatch.setattr(det, "MultiDetector", make("multi"))
    return log


def _camera(w=640, h=480):
    return np.full((h, w, 3), 80, np.uint8)


def test_split_overlay_switch_does_not_rebuild_on_4_3_camera(qapp, fake_detectors):
    """4:3 のカメラで分割 ↔ 重複を切り替えても検出器を作り直さない．1 人 ↔ 複数人も 1 回ずつ."""
    from motionlandmarker.gui.worker import Worker
    w = Worker()
    w.warm_up()
    assert fake_detectors["created"] == ["single"]
    w.process(_camera(), 0)
    w.process(_camera(), 33)
    assert fake_detectors["created"] == ["single", "single"]     # 起動時のダミーは 16:9（まだフレームが無い）
    w.set_mode(MODE_MULTI)
    w.process(_camera(), 66)
    assert fake_detectors["created"] == ["single", "single", "multi"]
    for mode in (MODE_OVERLAY, MODE_MULTI, MODE_OVERLAY):
        w.set_mode(mode)
        w.process(_camera(), 100)
    assert fake_detectors["created"] == ["single", "single", "multi"]
    w.set_mode(MODE_SINGLE)
    w.process(_camera(), 200)
    assert fake_detectors["created"][-1] == "single" and len(fake_detectors["created"]) == 4
    assert w.pipeline.mode == MODE_SINGLE


def test_prepare_uses_last_aspect_and_skips_depth_and_recording(fake_detectors, tmp_path):
    """ダミーは直前のフレームの縦横比で作り，深度推定に送らず，録画の予約を使わない（録画もしない）."""
    from motionlandmarker.pipeline import Pipeline
    pipe = Pipeline(MODE_SINGLE)
    calls = []
    pipe._depth_for = lambda bgr, ts: calls.append(bgr.shape) or None
    pipe.depth_enabled = True
    pipe.process(_camera(), 0)
    assert len(calls) == 1 and pipe.frame_size == (640, 480)
    pipe.start_recording(tmp_path, "s")
    pipe.prepare()
    assert len(calls) == 1                                   # ダミーは深度推定に送らない
    assert fake_detectors["shapes"][-1] == fake_detectors["shapes"][0] == (480, 640)
    assert pipe.recorder is None and pipe.frame_size == (640, 480)
    assert not (tmp_path / "csv").exists()
    res = pipe.process(_camera(), 33)                        # 予約は次の本物のフレームで始まる
    assert res.recording_error is None and pipe.recorder is not None and pipe.recorder.size == (640, 480)
    pipe.stop_recording()
    assert len(fake_detectors["created"]) == 1               # ダミーで作り直していない


def test_warm_up_failure_is_shown_and_retried(make_window, qapp, monkeypatch):
    """起動時のモデルの準備に失敗したら理由を出し，間をおいて再試行する（成功すれば使えるようになる）."""
    import motionlandmarker.gui.main_window as mw
    from motionlandmarker.pipeline import Pipeline
    from conftest import pump
    orig = Pipeline.prepare
    calls = []

    def flaky(self):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("ダウンロードできません")
        return orig(self)

    monkeypatch.setattr(Pipeline, "prepare", flaky)
    monkeypatch.setattr(mw.MainWindow, "WARM_UP_RETRY_MS", 300)
    w = make_window(wait_ready=False)
    assert pump(qapp, until=lambda: "ダウンロードできません" in w.status_label.text(), timeout=30)
    assert not w.worker_ready and "再試行" in w.status_label.text()
    assert pump(qapp, until=lambda: w.worker_ready, timeout=30)
    assert len(calls) == 2 and w.btn_import.isEnabled()
