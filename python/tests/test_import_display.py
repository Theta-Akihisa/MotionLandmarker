"""動画の処理で表示しないフレームの描画を省く（Pipeline.process(render=False)，import_video の want_display）．
検出器はモデルを使わない偽物（_synth の骨格を返す）."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from motionlandmarker.detectors import MODE_MULTI, MODE_OVERLAY, MODE_SINGLE
from motionlandmarker.pipeline import Pipeline
from _synth import multi_frame, people

from test_worker import fake_detectors  # noqa: F401  （fixture）


def _frames(n, w=640, h=360):
    return [np.full((h, w, 3), 40 + 10 * i, np.uint8) for i in range(n)]


def _fake_capture(frames):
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
    return FakeCapture


def _pipeline(mode):
    pipe = Pipeline(mode)
    # 3 人（番号 1..3）を返す検出器（時刻で少しずつ動く）
    pipe.detector.detect = lambda rgb, ts, depth=None: multi_frame(people(3, t=ts / 100), ts)
    return pipe


@pytest.mark.parametrize("mode", [MODE_SINGLE, MODE_MULTI, MODE_OVERLAY])
@pytest.mark.parametrize("style", ["raw", "skeleton", "overlay", "hidden"])
def test_render_false_skips_display_only(fake_detectors, mode, style):
    """render=False は表示用の画像だけを省く．検出・指標は render=True と同じで，live_style は書き換えない."""
    a, b = _pipeline(mode), _pipeline(mode)
    for p in (a, b):
        p.live_style = style
    for i, bgr in enumerate(_frames(3)):
        ra = a.process(bgr, i * 33)
        rb = b.process(bgr, i * 33, render=False)
        assert rb.image is None and rb.tiles == [] and rb.overlay is None and rb.depth_view is None
        assert rb.metrics == ra.metrics and rb.slot_metrics == ra.slot_metrics
        assert rb.frame.timestamp_ms == ra.frame.timestamp_ms
        if style != "hidden":
            assert ra.image is not None
            assert (ra.overlay is not None) if mode == MODE_OVERLAY else bool(ra.tiles)
    assert a.live_style == b.live_style == style
    a.close()
    b.close()


@pytest.mark.parametrize("multi", [False, True])
def test_import_without_on_frame_never_renders(fake_detectors, tmp_path, monkeypatch, multi):
    """コマンドラインの処理（on_frame なし）は表示用の画像を作らない．録画（CSV・JSON・動画）は描いた場合と同じ."""
    from motionlandmarker import importer

    frames = _frames(5)
    outs = {}
    for label, kwargs in (("plain", {}), ("shown", {"on_frame": lambda r: None})):
        pipe = _pipeline(MODE_MULTI if multi else MODE_SINGLE)
        flags = []
        orig = pipe.process
        pipe.process = lambda bgr, ts, **k: (flags.append(k.get("render", True)), orig(bgr, ts, **k))[1]
        monkeypatch.setattr(cv2, "VideoCapture", _fake_capture(frames))
        importer.import_video(tmp_path / "clip.mp4", tmp_path / label, pipe, multi_person=multi, **kwargs)
        monkeypatch.undo()
        pipe.close()
        assert flags == ([False] * 5 if label == "plain" else [True] * 5)
        outs[label] = {p.relative_to(tmp_path / label): p.read_bytes()
                       for p in sorted((tmp_path / label).rglob("*")) if p.is_file() and p.suffix != ".mp4"}
    assert outs["plain"] == outs["shown"] and len(outs["plain"]) >= 7


def test_gui_import_preview_frames_unchanged(qapp, fake_detectors, tmp_path, monkeypatch):
    """GUI の動画の処理：表示されるフレームは変わらない（GUI が前の結果を受け取ったら次のフレームを送る）．
    送らないフレームは描かず，送るフレームは描いてある."""
    import motionlandmarker.gui.worker as wk

    frames = _frames(9)
    monkeypatch.setattr(cv2, "VideoCapture", _fake_capture(frames))
    w = wk.Worker()
    w.pipeline.detector.detect = lambda rgb, ts, depth=None: multi_frame(people(3, t=ts / 100), ts)
    w.pipeline.live_style = "overlay"
    flags = []
    orig = w.pipeline.process
    w.pipeline.process = lambda bgr, ts, **k: (lambda r: (flags.append(r.rendered), r)[1])(orig(bgr, ts, **k))
    shown = []
    w.result.connect(lambda r: shown.append(r))
    # GUI が結果を受け取る（display_pending を下ろす）のは，3 フレーム目と 4 フレーム目と 7 フレーム目の処理の後
    w.import_progress.connect(lambda d, t: w.display_pending.clear() if d in (3, 4, 7) else None)
    done = []
    w.import_finished.connect(lambda r, e: done.append((r, e)))
    w.run_import(str(tmp_path / "clip.mp4"), str(tmp_path / "out"), False)
    assert done and done[0][1] == "" and done[0][0].frame_count == 8
    # 送ったのは 1 フレーム目（処理の開始時は下ろしてある）と，下ろした次のフレーム（4, 5, 8 フレーム目）
    ms = [int(round(i * 1000 / 30)) for i in (1, 4, 5, 8)]
    assert [r.frame.timestamp_ms for r in shown] == ms
    assert all(r.image is not None for r in shown)
    assert flags == [i in (1, 4, 5, 8) for i in range(1, 10)]
    w.pipeline.close()


def test_gui_import_decides_display_after_detection(qapp, fake_detectors, tmp_path, monkeypatch):
    """表示するかは検出の後（描く直前）に決める（前と同じく，GUI はそのフレームの検出の間まで受け取りを終えればよい）．
    検出の最中に display_pending が下りたフレームは表示する."""
    import motionlandmarker.gui.worker as wk

    frames = _frames(9)
    monkeypatch.setattr(cv2, "VideoCapture", _fake_capture(frames))
    w = wk.Worker()
    log = []
    n = [0]

    def detect(rgb, ts, depth=None):
        n[0] += 1
        log.append(("detect", n[0]))
        if n[0] in (3, 4, 7):
            w.display_pending.clear()          # GUI が前の結果を受け取った（このフレームの検出の最中）
        return multi_frame(people(3, t=ts / 100), ts)
    w.pipeline.detector.detect = detect
    w.pipeline.live_style = "overlay"
    pending = w.display_pending.is_set
    monkeypatch.setattr(w.display_pending, "is_set", lambda: (log.append(("ask", n[0])), pending())[1])
    shown = []
    w.result.connect(lambda r: shown.append(r))
    w.run_import(str(tmp_path / "clip.mp4"), str(tmp_path / "out"), False)
    ms = [int(round(i * 1000 / 30)) for i in (1, 3, 4, 7)]
    assert [r.frame.timestamp_ms for r in shown] == ms
    assert all(r.image is not None for r in shown)
    # 各フレームで，表示するかを聞くのは検出の後
    for k in range(1, 10):
        assert log.index(("detect", k)) < log.index(("ask", k))
    assert ("ask", 0) not in log
    w.pipeline.close()
