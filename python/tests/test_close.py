"""閉じる・中止と推論ワーカーの競合，閉じたときの出力の整合（offscreen．カメラを開かず，モデルを読まない．出力は tmp）."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

import motionlandmarker.gui.main_window as mw

from conftest import pump

SIZE = (320, 180)


def _write_video(path: Path, count: int, fps: float = 25.0) -> Path:
    """合成の動画（tmp）．フレームごとに明るさを変える."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, SIZE)
    for i in range(count):
        w.write(np.full((SIZE[1], SIZE[0], 3), (i * 7) % 256, np.uint8))
    w.release()
    return path


def _frame(i: int = 0) -> np.ndarray:
    return np.full((SIZE[1], SIZE[0], 3), 50 + i % 100, np.uint8)


def _outputs(root: Path, stem: str) -> dict[str, bytes]:
    """ある名前の出力（csv / json / 動画）の中身."""
    files = list((root / "csv" / stem).glob("*")) + list((root / "json" / stem).glob("*"))
    files += [root / f"video_{v}" / f"{stem}_{v}.mp4" for v in ("raw", "overlay", "skeleton")]
    return {str(p.relative_to(root)): p.read_bytes() for p in files if p.exists()}


def _video_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def _assert_consistent(root: Path, stem: str, multi: bool = False) -> int:
    """動画・CSV・JSON のフレーム数が揃っていて，JSON が読めること．フレーム数を返す."""
    counts = {}
    for v in ("raw", "overlay", "skeleton"):
        counts[f"video_{v}"] = _video_frames(root / f"video_{v}" / f"{stem}_{v}.mp4")
    for name in ("face", "hand", "pose", "metrics"):
        with open(root / "csv" / stem / f"{stem}_{name}.csv", encoding="utf-8") as f:
            counts[f"csv_{name}"] = sum(1 for _ in f) - 1
    for name in ("face", "hand", "pose") + (("people",) if multi else ()):
        with open(root / "json" / stem / f"{stem}_{name}.json", encoding="utf-8") as f:
            counts[f"json_{name}"] = len(json.load(f))
    assert len(set(counts.values())) == 1, counts
    n = next(iter(counts.values()))
    assert n > 0, counts
    return n


def _choose_file(monkeypatch, path: Path):
    monkeypatch.setattr(mw.QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(path), "")))


def _block_worker(w):
    """ワーカーのスレッドを 1 フレームの処理の中で止める．(入った印, 進める印) を返す."""
    pipe = w.wt.worker.pipeline
    orig = pipe.process
    entered, gate = threading.Event(), threading.Event()

    def blocked(bgr, ts, *a, **k):
        if not gate.is_set():
            entered.set()
            gate.wait(10)
        return orig(bgr, ts, *a, **k)

    pipe.process = blocked
    w.wt.worker.busy.set()
    w._submit.emit(_frame(), 0)
    assert entered.wait(5), "ワーカーがフレームの処理に入らない"
    return entered, gate


def _import_once(w, qapp, monkeypatch, video: Path):
    _choose_file(monkeypatch, video)
    w._import_video()
    assert w.importing
    assert pump(qapp, until=lambda: not w.importing, timeout=60), "動画の処理が終わらない"


# ---------------------------------------------------------------- H1: 閉じる・中止と処理の開始の競合

def test_close_before_import_starts_keeps_previous_output(make_window, qapp, monkeypatch, tmp_path):
    """ファイルを選んだ直後（ワーカーが前のフレームを処理している間）に閉じると，動画の処理を始めずに終わる．
    前回の同じ名前の出力は上書きされない."""
    w = make_window()
    root = w.output_root
    video = _write_video(tmp_path / "in" / "clip.mp4", 40)
    _import_once(w, qapp, monkeypatch, video)
    before = _outputs(root, "clip")
    assert before and "動画の処理に失敗" not in w.msg_label.text()

    # 同じ名前の別の動画（処理されてしまえば出力の中身が変わる）
    _choose_file(monkeypatch, _write_video(tmp_path / "in2" / "clip.mp4", 60))
    _, gate = _block_worker(w)
    w._import_video()                   # run_import はワーカーのキューで待つ
    threading.Timer(0.3, gate.set).start()
    t0 = time.monotonic()
    w.close()
    elapsed = time.monotonic() - t0
    assert not w.wt.thread.isRunning()
    assert elapsed < 10, elapsed
    assert _outputs(root, "clip") == before


def test_cancel_before_import_starts(make_window, qapp, monkeypatch, tmp_path):
    """処理が始まる前に中止しても，中止が消されずに処理しない（前回の出力も上書きしない）."""
    w = make_window()
    root = w.output_root
    video = _write_video(tmp_path / "in" / "clip.mp4", 40)
    _import_once(w, qapp, monkeypatch, video)
    before = _outputs(root, "clip")

    _choose_file(monkeypatch, _write_video(tmp_path / "in2" / "clip.mp4", 60))
    _, gate = _block_worker(w)
    w._import_video()
    w._cancel_import()
    gate.set()
    assert pump(qapp, until=lambda: not w.importing, timeout=30)
    assert "中止" in w.msg_label.text()
    assert _outputs(root, "clip") == before
    # 次の処理は中止の印に引きずられない
    _import_once(w, qapp, monkeypatch, video)
    assert "処理しました" in w.msg_label.text()


# ---------------------------------------------------------------- 処理中・録画中に閉じたときの出力

@pytest.mark.parametrize("multi", [False, True])
def test_close_while_importing_writes_consistent_output(make_window, qapp, monkeypatch, tmp_path, multi):
    w = make_window()
    if multi:
        w.person_mode = mw.MODE_MULTI           # 書き出しの形式だけ（検出器はモデルなし）
    pipe = w.wt.worker.pipeline
    orig = pipe.process

    def slow(bgr, ts, *a, **k):
        time.sleep(0.01)
        return orig(bgr, ts, *a, **k)

    pipe.process = slow
    progress = []
    w.wt.worker.import_progress.connect(lambda d, t: progress.append(d))
    video = _write_video(tmp_path / "in" / "long.mp4", 400)
    _choose_file(monkeypatch, video)
    w._import_video()
    assert pump(qapp, until=lambda: progress and progress[-1] >= 20, timeout=60)
    t0 = time.monotonic()
    w.close()
    assert time.monotonic() - t0 < 30
    assert not w.wt.thread.isRunning()
    n = _assert_consistent(w.output_root, "long", multi=multi)
    assert n < 399                              # 途中で中止した


def test_close_while_recording_writes_consistent_output(make_window, qapp):
    w = make_window()

    def feed(i):
        w._on_camera_frame(_frame(i), i * 33)
        pump(qapp, until=lambda: not w.wt.worker.busy.is_set(), timeout=10)

    i = 0
    while not w.frame_seen:
        feed(i); i += 1
        pump(qapp, 0.01)
    w._toggle_recording()
    assert w.recording
    for _ in range(15):
        feed(i); i += 1
    w.close()
    assert not w.wt.thread.isRunning()
    stems = [p.name for p in (w.output_root / "csv").iterdir()]
    assert len(stems) == 1 and stems[0].startswith("live_")
    assert _assert_consistent(w.output_root, stems[0]) >= 10
