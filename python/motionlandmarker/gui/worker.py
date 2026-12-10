"""推論ワーカー（別スレッド）．1 フレームだけ in-flight にし，追いつかない分は捨てる．動画の取り込みもここで行う."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import QMetaObject, QObject, Qt, QThread, Signal, Slot

from ..detectors import MODE_SINGLE, is_multi
from ..importer import import_video
from ..pipeline import Pipeline


class Worker(QObject):
    result = Signal(object)                            # pipeline.Processed
    ready = Signal()
    mode_changed = Signal(int)
    mode_failed = Signal(int, str)                     # 戻したモード，理由（モードの切り替えの失敗）
    failed = Signal(str)                               # フレームの処理の失敗
    warm_up_failed = Signal(str)                       # 起動時のモデルの準備（warm_up）の失敗．GUI が後で再試行する
    import_progress = Signal(int, int)
    import_finished = Signal(object, str)              # Recorder | None, error message
    recording_stopped = Signal(object, str)            # Recorder | None, error message

    def __init__(self):
        super().__init__()
        self.pipeline = Pipeline(MODE_SINGLE)
        # 処理を待っているカメラのフレームがある（GUI が送る前に立て，ワーカーが process の終わりに下ろす）
        self.busy = threading.Event()
        # モードの切り替え・動画の処理の最中（GUI はこの間カメラのフレームを送らない）．busy とは分ける
        # （busy を下ろすと，キューで待っているフレームの分まで下ろしてしまい，待つフレームが 2 枚になる）
        self.task_running = threading.Event()
        # 動画の処理の中止の印．立てるのは GUI（中止・終了），下ろすのも GUI（処理を始める直前）．
        # ワーカーは下ろさない（処理を始める前に立てられた中止を消してしまわないように）
        self.cancel_import = threading.Event()
        # ウィンドウを閉じた（WorkerThread.stop）．この後にキューから出てくる処理はしない
        self.closing = threading.Event()
        # 動画の処理中の表示用の結果を GUI がまだ受け取っていない（GUI が _on_result で下ろす）．
        # 処理は GUI を待たずに進むので，受け取っていない間は次の結果を送らない（キューに溜めない）
        self.display_pending = threading.Event()

    def _show_import_frame(self, result):
        if not self.display_pending.is_set():
            self.display_pending.set()
            self.result.emit(result)

    @Slot()
    def warm_up(self):
        """モデルを先に読み込む（最初のフレームで待たされないように）."""
        if self.closing.is_set():
            return
        try:
            self.pipeline.prepare()
            self.ready.emit()
        except Exception as e:
            self.warm_up_failed.emit(str(e).strip() or type(e).__name__)

    @Slot(object, int)
    def process(self, bgr, ms: int):
        if self.closing.is_set():
            self.busy.clear()
            return
        try:
            self.result.emit(self.pipeline.process(bgr, ms))
        except Exception as e:
            # 1 フレームの失敗で止めない（次のフレームは処理する）．原因は画面に出す
            self.failed.emit(f"{type(e).__name__}: {str(e).strip().splitlines()[-1] if str(e).strip() else ''}")
        finally:
            self.busy.clear()

    @Slot(int)
    def set_mode(self, mode: int):
        """モードを切り替え，検出器を先に作っておく．作れなかったら（ultralytics が無い，YOLO の重みの
        ダウンロードの失敗など）元のモードに戻し，戻したモードと理由を mode_failed で知らせる."""
        if self.closing.is_set():
            return
        self.task_running.set()
        old = self.pipeline.mode
        try:
            self.pipeline.set_mode(mode)
            # 分割 ↔ 重複 は検出が同じで検出器を作り直さないので，ダミーを流さない
            if is_multi(mode) != is_multi(old):
                self.pipeline.prepare()         # 検出器はここで作られる（失敗するならここ）
            self.mode_changed.emit(mode)
        except Exception as e:
            msg = str(e).strip() or type(e).__name__
            try:
                self.pipeline.set_mode(old)
                self.pipeline.prepare()
            except Exception as e2:
                msg += f"（元のモードにも戻せません: {e2}）"
            self.mode_failed.emit(self.pipeline.mode, msg)
        finally:
            self.task_running.clear()

    @Slot(str, str, bool)
    def run_import(self, video: str, output_root: str, multi: bool):
        if self.closing.is_set():
            return      # 閉じた後（ファイルを選んだ直後に閉じた）．処理も書き出しもしない
        self.task_running.set()
        self.display_pending.clear()
        try:
            r = import_video(Path(video), Path(output_root), self.pipeline, multi,
                             progress=lambda d, t: self.import_progress.emit(d, t),
                             is_cancelled=self.cancel_import.is_set,
                             on_frame=self._show_import_frame,
                             # GUI が前の結果を受け取っていない間は送らないので，表示用の画像も作らない
                             want_display=lambda: not self.display_pending.is_set())
            self.import_finished.emit(r, "")
        except Exception as e:
            self.import_finished.emit(None, str(e))
        finally:
            self.task_running.clear()

    @Slot()
    def stop_recording(self):
        """録画を止めて書き出しを閉じる（動画の書き出しを閉じるのに時間がかかるので GUI のスレッドでは行わない）."""
        try:
            r = self.pipeline.stop_recording()
            # 一部の書き出しを閉じられなくても，それまでのフレームは保存されているので録画として知らせる
            self.recording_stopped.emit(r, (r.finish_error or "") if r is not None else "")
        except Exception as e:
            self.recording_stopped.emit(None, f"{type(e).__name__}: {e}")

    @Slot()
    def shutdown(self):
        """後片付け（録画の書き出しを閉じ，モデルを閉じる）をしてから，このスレッドのイベントループを止める."""
        try:
            self.pipeline.close()
        except Exception as e:
            print("終了処理に失敗しました:", e, file=sys.stderr, flush=True)
        finally:
            QThread.currentThread().quit()


class WorkerThread:
    """Worker を別スレッドで動かすための入れ物."""

    STOP_TIMEOUT_MS = 60000          # 録画・動画の処理の書き出しを閉じるのを待つ
    SHORT_STOP_TIMEOUT_MS = 5000     # 保存するものが無いとき（推論やモデルの読み込みの途中なら待たずに終える）
    _unfinished: list["WorkerThread"] = []   # 終了を待ちきれなかったもの（動いている QThread を破棄しないように持っておく）

    def __init__(self):
        self.thread = QThread()
        self.worker = Worker()
        self.worker.moveToThread(self.thread)
        self.thread.start()

    def stop(self, timeout_ms: int | None = None) -> bool:
        """動画の処理を中止させ，ワーカーのスレッドで後片付けをしてからスレッドを止める．止まったら True．

        後片付け（shutdown）はワーカーのスレッドのキューに積むので，処理中の動画（run_import）が中止して
        戻ってから実行される．shutdown の最後にイベントループを止めるので，ここではスレッドの終了を待つだけでよい
        （quit を先に呼ぶと，積んだ shutdown が実行されないまま止まることがある）．"""
        self.worker.closing.set()
        self.worker.cancel_import.set()
        QMetaObject.invokeMethod(self.worker, "shutdown", Qt.ConnectionType.QueuedConnection)
        finished = self.thread.wait(self.STOP_TIMEOUT_MS if timeout_ms is None else timeout_ms)
        if not finished:
            # 動いている QThread を破棄すると異常終了するので，参照を残しておく（run() はプロセスをそのまま終える）
            print("推論のスレッドが終わらないまま終了します", file=sys.stderr, flush=True)
            WorkerThread._unfinished.append(self)
        return finished

    @classmethod
    def any_unfinished(cls) -> bool:
        return any(w.thread.isRunning() for w in cls._unfinished)
