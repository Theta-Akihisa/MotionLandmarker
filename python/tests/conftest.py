"""共通の fixture．

- Qt は offscreen（画面を出さない）．QApplication はセッションで 1 つ．
- MainWindow はユーザーの QSettings を使わない（tmp の INI に差し替える．保存先も tmp）．
- MainWindow はカメラを開かない（カメラの一覧を空にしたうえで，作った直後に frame を外して stop する）．
- 既定の GUI のテスト（window）は検出器をモデルなしの空の結果に差し替える（MediaPipe / YOLO を読まない）．
  本物の検出器で動かすのは make_window(real_models=True)（@pytest.mark.models のテストだけで使う）．
- ユーザーの録画（RECORDINGS）は読むだけ．無ければ skip．
"""
from __future__ import annotations

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"       # PySide6 を読み込む前に

import time
from pathlib import Path

import numpy as np
import pytest

# 起動したシェルで ML_DEPTH=off なら，深度推定を読むテスト（@pytest.mark.depth）は走らせない
# （各テストの中では ML_DEPTH を消すので，ここで先に覚えておく）
_SHELL_DEPTH_OFF = os.environ.get("ML_DEPTH", "").strip().lower() in ("off", "0", "false", "no")

RECORDINGS = Path.home() / "Documents" / "MotionLandmarker" / "results_data" / "video_raw"
REPO = Path(__file__).resolve().parents[2]


def pytest_runtest_setup(item):
    if _SHELL_DEPTH_OFF and item.get_closest_marker("depth") is not None:
        pytest.skip("環境変数 ML_DEPTH=off のため深度推定のテストは走らせない")


@pytest.fixture(autouse=True)
def _no_ml_depth_from_shell(monkeypatch):
    """シェルの ML_DEPTH に結果が左右されないように（必要なテストは自分で設定する）."""
    monkeypatch.delenv("ML_DEPTH", raising=False)


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(["pytest"])
    yield app


def pump(app, seconds: float = 0.0, until=None, timeout: float = 60.0):
    """Qt のイベントを回す．until を渡すとそれが真になるまで（timeout 秒まで）．until の最後の値を返す."""
    t0 = time.monotonic()
    while True:
        app.processEvents()
        if until is not None:
            if until():
                return True
            if time.monotonic() - t0 > timeout:
                return False
        elif time.monotonic() - t0 >= seconds:
            return True
        time.sleep(0.01)


@pytest.fixture
def settings_ini(tmp_path, monkeypatch):
    """main_window の QSettings を tmp の INI に差し替える（ユーザーの設定を読み書きしない）．保存先も tmp にする."""
    from PySide6.QtCore import QSettings
    import motionlandmarker.gui.main_window as mw
    ini = str(tmp_path / "settings.ini")
    monkeypatch.setattr(mw, "QSettings", lambda *a, **k: QSettings(ini, QSettings.Format.IniFormat))
    s = QSettings(ini, QSettings.Format.IniFormat)
    s.setValue("outputRoot", str(tmp_path / "results_data"))
    s.sync()
    return ini


@pytest.fixture
def no_models(monkeypatch):
    """ウィンドウの推論ワーカーのパイプラインだけを，モデルを読まないものに差し替える
    （検出は空の結果，深度推定は使わない）．テストの中で自分で作る Pipeline は本物のまま."""
    import motionlandmarker.gui.worker as worker
    from motionlandmarker.landmarks import Frame
    from motionlandmarker.pipeline import Pipeline

    class NoModelPipeline(Pipeline):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.detector.detect = lambda rgb, ts, depth=None: Frame(timestamp_ms=int(ts))

        def _depth_for(self, bgr, timestamp_ms):
            return None                 # 深度推定をオンにした状態で起動しても Depth Pro 2 を読まない

    monkeypatch.setattr(worker, "Pipeline", NoModelPipeline)


@pytest.fixture
def make_window(qapp, settings_ini, monkeypatch, request):
    """MainWindow を作る関数．settings は事前に INI に書く値（前回の設定）．閉じるのは fixture が行う."""
    from PySide6.QtCore import QSettings
    import motionlandmarker.gui.main_window as mw
    windows = []

    def make(settings: dict | None = None, size=(1600, 1000), real_models: bool = False, wait_ready: bool = True):
        if not real_models:
            request.getfixturevalue("no_models")
        s = QSettings(settings_ini, QSettings.Format.IniFormat)
        for k, v in (settings or {}).items():
            s.setValue(k, v)
        s.sync()
        # カメラを開かない：一覧を空にする（select → start が走らない）
        monkeypatch.setattr(mw.Camera, "devices", staticmethod(lambda: []))
        w = mw.MainWindow()
        windows.append(w)
        # 本物のカメラを使わない（念のため．一覧を空にしていても外して止める）
        w.camera.frame.disconnect(w._on_camera_frame)
        w.camera.stop()
        w.resize(*size)
        w.show()
        pump(qapp, 0.05)
        if wait_ready:
            assert pump(qapp, until=lambda: w.worker_ready, timeout=120), "推論ワーカーの準備が終わらない"
            pump(qapp, 0.05)
        return w

    yield make
    for w in windows:
        w.close()
    pump(qapp, 0.05)


@pytest.fixture
def window(make_window):
    """既定の MainWindow（前回の設定なし．モデルは読まない）."""
    return make_window()


@pytest.fixture(scope="session")
def bus_frames():
    """ultralytics 同梱の bus.jpg を 1280×720 に置き，少しずつ横へずらした 12 フレーム（BGR）."""
    ultralytics = pytest.importorskip("ultralytics")
    import cv2
    bus = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    assert bus is not None
    H, W = 720, 1280
    img = cv2.resize(bus, (int(bus.shape[1] * H / bus.shape[0]), H))
    frames = []
    for i in range(12):
        canvas = np.zeros((H, W, 3), np.uint8)
        x = 100 + i * 4
        canvas[:, x:x + img.shape[1]] = img[:, :W - x]
        frames.append(canvas)
    return frames


def load_fixture_script():
    """scripts/make_normalize_fixture.py をモジュールとして読む（scripts/ に __pycache__ を作らない）."""
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location("make_normalize_fixture", REPO / "scripts" / "make_normalize_fixture.py")
    mod = importlib.util.module_from_spec(spec)
    saved, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = saved
    return mod


def recording(name: str) -> Path:
    """ユーザーの録画のパス（無ければ skip）."""
    p = RECORDINGS / name
    if not p.exists():
        pytest.skip(f"録画がありません: {p}")
    return p


def cut_clip(src: Path, dst: Path, start: int, count: int, size=(960, 540), fps: float = 25.0) -> Path:
    """録画の一部（start から count フレーム）を tmp に書き出す（元の録画は読むだけ）."""
    import cv2
    cap = cv2.VideoCapture(str(src))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    dst.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    n = 0
    for _ in range(count):
        ok, f = cap.read()
        if not ok:
            break
        w.write(cv2.resize(f, size))
        n += 1
    w.release()
    cap.release()
    assert n == count, f"{src} から {count} フレームを読めない"
    return dst


def read_frames(src: Path, start: int, count: int) -> list[np.ndarray]:
    import cv2
    cap = cv2.VideoCapture(str(src))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out = []
    for _ in range(count):
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    assert len(out) == count
    return out
