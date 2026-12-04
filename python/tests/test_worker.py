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


@pytest.mark.parametrize("mode", [MODE_SINGLE, MODE_MULTI, MODE_OVERLAY])
def test_too_tall_frame_is_rejected_before_detection(fake_detectors, mode):
    """幅 640 にすると高さが 32767 以上になる画像は，検出器（MediaPipe が落ちる）・深度推定に渡さず ValueError．
    入力のサイズも覚えない（prepare のダミーが同じ大きさにならないように）．全モード同じ."""
    from motionlandmarker.pipeline import Pipeline
    pipe = Pipeline(mode)
    depth = []
    pipe._depth_for = lambda bgr, ts: depth.append(bgr.shape) or None
    pipe.depth_enabled = True
    pipe.process(_camera(), 0)
    shapes = list(fake_detectors["shapes"])
    for h, w in ((1100, 20), (1024, 20), (40000, 640)):
        with pytest.raises(ValueError, match="大きすぎて"):
            pipe.process(np.zeros((h, w, 3), np.uint8), 33)
    assert fake_detectors["shapes"] == shapes and len(depth) == 1
    assert pipe.frame_size == (640, 480)
    res = pipe.process(np.zeros((1023, 20, 3), np.uint8), 66)    # 高さ 32736：まだ扱える
    assert res is not None and fake_detectors["shapes"][-1] == (32736, 640)
    pipe.close()


def test_worker_reports_too_tall_frame(qapp, fake_detectors):
    """ライブ：極端に縦長のフレームは落ちずに failed で知らせ，busy を下ろす（次のフレームは処理する）."""
    from motionlandmarker.gui.worker import Worker
    w = Worker()
    failed, results = [], []
    w.failed.connect(failed.append)
    w.result.connect(results.append)
    w.busy.set()
    w.process(np.zeros((1100, 20, 3), np.uint8), 0)
    assert len(failed) == 1 and "大きすぎて" in failed[0] and not results and not w.busy.is_set()
    w.busy.set()
    w.process(_camera(), 33)
    assert len(results) == 1 and not w.busy.is_set()
    w.pipeline.close()


def test_import_stops_and_closes_recording_on_too_tall_frame(fake_detectors, tmp_path, monkeypatch):
    """動画の処理：途中で極端に縦長のフレームが来たら例外で止まり，それまでの録画は閉じてある."""
    import cv2
    from motionlandmarker.importer import import_video
    from motionlandmarker.pipeline import Pipeline

    frames = [_camera() for _ in range(5)] + [np.zeros((1100, 20, 3), np.uint8)] + [_camera()]

    class FakeCapture:
        def __init__(self, path):
            self.i = 0

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return len(frames)
            if prop == cv2.CAP_PROP_FPS:
                return 30.0
            if prop == cv2.CAP_PROP_POS_MSEC:
                return self.i * 1000 / 30
            return 0.0

        def read(self):
            if self.i >= len(frames):
                return False, None
            self.i += 1
            return True, frames[self.i - 1]

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    pipe = Pipeline(MODE_SINGLE)
    with pytest.raises(ValueError, match="大きすぎて"):
        import_video(tmp_path / "clip.mp4", tmp_path / "out", pipe)
    assert pipe.recorder is None and pipe._pending_recording is None
    monkeypatch.undo()
    cap = cv2.VideoCapture(str(tmp_path / "out" / "video_raw" / "clip_raw.mp4"))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 4     # 先頭フレームは記録に含めない
    cap.release()
    pipe.close()


def test_mode_switch_and_import_keep_busy_of_queued_frame(qapp, fake_detectors, monkeypatch, tmp_path):
    """モードの切り替え・動画の処理は busy を触らない（キューで待っているフレームの busy を下ろさない）．
    その最中は task_running を立て，GUI はカメラのフレームを送らない."""
    import motionlandmarker.gui.worker as wk
    w = wk.Worker()
    w.warm_up()
    seen = []
    orig = w.pipeline.set_mode
    w.pipeline.set_mode = lambda m: (seen.append(w.task_running.is_set()), orig(m))
    w.busy.set()                    # GUI が次のフレームを送った（キューで待っている）
    w.set_mode(MODE_SINGLE)
    w.set_mode(MODE_MULTI)          # 検出器を作り直す（prepare を通る）
    assert seen == [True, True] and w.busy.is_set() and not w.task_running.is_set()

    def fake_import(*a, **k):
        seen.append(w.task_running.is_set())
        raise RuntimeError("読めません")
    monkeypatch.setattr(wk, "import_video", fake_import)
    w.run_import(str(tmp_path / "x.mp4"), str(tmp_path), False)
    assert seen[-1] is True and w.busy.is_set() and not w.task_running.is_set()
    w.process(_camera(), 0)         # 待っていたフレームの処理が終わって下ろす
    assert not w.busy.is_set()
    w.pipeline.close()


def test_camera_frame_not_sent_while_worker_task_running(window):
    """モードの切り替え・動画の処理の最中（task_running）はカメラのフレームを送らない."""
    w = window
    sent = []
    w._submit.disconnect()
    w._submit.connect(lambda bgr, ms: sent.append(ms))
    w.wt.worker.task_running.set()
    try:
        w._on_camera_frame(_camera(), 0)
        assert sent == [] and not w.wt.worker.busy.is_set()
    finally:
        w.wt.worker.task_running.clear()
    w._on_camera_frame(_camera(), 33)
    assert sent == [33] and w.wt.worker.busy.is_set()
    w.wt.worker.busy.clear()
