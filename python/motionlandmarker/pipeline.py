"""検出 → 指標 → 描画 → 録画 の流れ（GUI に依存しない）．Swift 版 LandmarkPipeline の移植."""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .detectors import Detector, MODE_SINGLE, MODE_OVERLAY, is_multi
from . import depth as D
from .landmarks import Frame
from .recorder import Recorder
from . import metrics as M
from . import renderer

INFERENCE_WIDTH = 640
# 検出に使う画像（幅 INFERENCE_WIDTH に縮めたもの）の幅か高さがこれ以上なら処理しない．MediaPipe の中の OpenCV の
# remap が扱えず（SHRT_MAX 未満の assertion）プロセスごと落ちるため（サイドカー landmarker.py の MAX_DETECTION_SIDE と同じ）
MAX_DETECTION_SIDE = 32767


@dataclass
class Processed:
    """1 フレームの処理結果."""
    image: np.ndarray | None                     # 表示用の全体映像（BGR．非表示なら None）
    frame: Frame
    metrics: dict[str, float]                    # 中央の人物（1 人モードでは検出した 1 人）の指標
    recorded: int                                # 録画済みフレーム数
    tiles: list[renderer.Tile] = field(default_factory=list)            # 複数人モードの人物ごとの Box（番号順）
    overlay: renderer.Overlay | None = None                              # 複数人（重複）の重ね合わせ
    depth_view: "D.DepthView | None" = None                             # 1人モードで深度推定を使うときの深度の画像
    slot_metrics: dict[int, dict[str, float]] = field(default_factory=dict)   # 人物番号 -> 指標（複数人モード）
    recording_error: str | None = None           # このフレームで録画を始められなかった・続けられなかったとき，その理由
    # 書き出しに失敗して止めた録画（それまでのフレームは閉じて保存してある）．始められなかったときは None
    recording_stopped: Recorder | None = None
    # 状態表示用（GUI のスレッドから検出器を直接読まないように，処理したスレッドで作って渡す）
    accel: str = ""                              # 使っている演算装置（例: "MediaPipe CPU · YOLO MPS"）
    depth_status: str = ""                       # 深度推定の状態（例: "深度 160 ms"）
    rendered: bool = True                        # 表示用の画像を作ったか（process の render が偽なら作らない）


class Pipeline:
    """1 フレームずつ同期的に処理する．スレッド安全（lock）."""

    def __init__(self, mode: int = MODE_SINGLE):
        self.detector = Detector(mode)
        self.mode = mode
        self.reference_slot = 1                       # 重ね合わせの基準の人（GUI のグラフの人物セレクタ）
        # 深度推定（全モード．既定はオフ）．カメラ映像は別スレッドで最新のフレームだけを推定し，
        # 動画の処理（depth_sync = True）は毎フレームその場で推定する
        self.depth_enabled = False
        self.depth_sync = False
        self._depth_async: D.DepthEstimator | None = None
        self._depth_model: D.DepthModel | None = None     # 動画の処理用（同期）．処理が終わったら捨てる
        self._closed_estimators: list[D.DepthEstimator] = []   # 止めたが終わるのを待っていないもの
        self.depth_used = False                       # 直近のフレームで深度マップを使えたか
        self._depth_view: D.DepthView | None = None   # 直近に作った深度の画像（新しい深度マップが来たときだけ作り直す）
        # 複数人モードのカメラ映像では，人どうしの切り出しが重なっているときだけ頻繁に推定する（重なりが無ければ距離の更新だけ）．
        # 1 人モードは距離と肩幅の更新に使い，常に SINGLE_INTERVAL_MS ごと（YOLO が無いので GPU の取り合いは無い）
        self._depth_needed = True
        self._depth_last_submit = -10**9
        self._camera_changed = False                  # カメラを切り替えた（次のフレームで覚えている距離・肩幅と深度の画像を捨てる）
        self.lock = threading.Lock()
        self.recorder: Recorder | None = None
        # 録画の開始の予約（出力先，名前，複数人か）．録画のサイズを決めるため，次に処理するフレームで Recorder を作る
        self._pending_recording: tuple[Path, str, bool] | None = None
        self.previous: Frame | None = None
        self.previous_by_slot: dict[int, Frame] = {}
        self.tile_aspects: dict[int, float] = {}     # タイル数 -> 表示のマスの縦横比（GUI が設定する．無ければ既定値）
        self.draw_options = renderer.DrawOptions()
        self.live_style = "overlay"   # raw | skeleton | overlay | hidden
        self.frame_size = (1280, 720)
        self.fps_hint = 30.0

    def set_mode(self, mode: int):
        with self.lock:
            self.detector.set_mode(mode)
            self.mode = mode
            self.previous = None
            self.previous_by_slot = {}

    def set_depth(self, on: bool):
        """深度推定を使うかどうか（GUI のスレッドから呼ばれるので待たない．別スレッドの停止は次のフレームで行う）．
        使えない環境（未インストール，ML_DEPTH=off）ではオンにしない．"""
        self.depth_enabled = on and D.available()

    def reset_depth_focal(self):
        """カメラを切り替えたら，深度推定が覚えている焦点距離を捨てて推定し直させる
        （同じ幅のまま画角の違うカメラに替わると，前のカメラの焦点距離で距離を計算し続けるため）．
        前のカメラの深度マップ・待っているフレームも捨てる（depth.DepthEstimator.reset_focal）．
        GUI のスレッドから呼ぶので待たない（ロックを取らない）．検出器が覚えている距離・肩幅と深度の画像は，
        推論のスレッドが次のフレームで捨てる."""
        self._camera_changed = True
        a = self._depth_async
        if a is not None:
            a.reset_focal()

    @property
    def depth_status(self) -> str:
        """状態表示用（例：「深度 CPU 160 ms」．使えなければその理由）."""
        if not self.depth_enabled:
            return ""
        a = self._depth_async
        if a is not None and a.error:
            return "深度：使えません"
        if a is not None and a.last_ms:
            return f"深度 {a.last_ms:.0f} ms"
        return "深度：準備中"

    def _depth_for(self, bgr: np.ndarray, timestamp_ms: int) -> "D.DepthMap | None":
        camera_changed = self._camera_changed
        if camera_changed:
            # 前のカメラの深度マップから求めた距離・肩幅（GEOMETRY_HOLD_FRAMES まで使い続ける）と深度の画像を使わない
            self._camera_changed = False
            self.detector.clear_geometry()
            self._depth_view = None
        if not self.depth_enabled:
            if self._depth_async is not None:
                # ここ（ロックの中）では待たない．終わるのを待つのは close() で
                self._depth_async.close()
                # 終わったものは持たない（最後の深度マップを抱えたまま残さない）
                self._closed_estimators = [e for e in self._closed_estimators if not e.close()] + [self._depth_async]
                self._depth_async = None
            self._depth_model = None
            self.detector.clear_geometry()
            self._depth_view = None
            return None
        # このスレッド（YOLO と同じ）で GPU のロックを有効にしてから深度推定を始める
        D.enable_gpu_lock()
        if self.depth_sync:
            if self._depth_model is None:
                self._depth_model = D.DepthModel()
            return self._depth_model.estimate(bgr, timestamp_ms)
        if self._depth_async is None:
            self._depth_async = D.DepthEstimator()
        if is_multi(self.mode):
            self._depth_async.interval_ms = D.INTERVAL_MS
            interval = D.INTERVAL_MS if self._depth_needed else D.IDLE_INTERVAL_MS
        else:
            interval = self._depth_async.interval_ms = D.SINGLE_INTERVAL_MS
        # 切り替えの直後のフレームは深度推定に送らない（切り替えの前に取り込んで推論のワーカーで待っていた前のカメラの
        # フレームのことがあり，その深度マップが新しいカメラのフレームに使われないように．次のフレームから送る）
        if not camera_changed and (timestamp_ms - self._depth_last_submit >= interval
                                   or timestamp_ms < self._depth_last_submit):
            self._depth_async.submit(bgr, timestamp_ms)
            self._depth_last_submit = timestamp_ms
        if camera_changed:
            # 印を消費したフレームは深度なしで検出する（GUI のスレッドが reset_focal で前のカメラの深度マップを
            # 捨てる前にここへ来ると，latest() が前のカメラの深度マップを返し，距離・肩幅を覚え直してしまうため）
            return None
        return self._depth_async.latest(timestamp_ms)

    def _latest_depth_view(self, depth: "D.DepthMap | None") -> D.DepthView:
        """1人モードで映像の右に出す深度の画像．古さに関係なく最新の深度マップから作る（表示だけなので）．
        新しい深度マップが来たときだけ色付けし直す．まだ無ければ image が None（推定中）."""
        dm = depth if depth is not None else (self._depth_async.latest_any() if self._depth_async is not None else None)
        if dm is not None and (self._depth_view is None or self._depth_view.timestamp_ms != dm.timestamp_ms):
            self._depth_view = D.colorize(dm) or self._depth_view
        return self._depth_view if self._depth_view is not None else D.DepthView(None)

    def reset_timing(self):
        with self.lock:
            self.previous = None
            self.previous_by_slot = {}

    def reset_tracking(self):
        """人物の追跡と人物番号を最初からやり直す（動画の処理の前後．番号が 1 から振られるように）."""
        with self.lock:
            self.detector.close()
            self.previous = None
            self.previous_by_slot = {}

    def prepare(self):
        """検出器を先に作っておく（真っ黒のダミーのフレームを 1 枚処理する．起動時とモードの切り替え）．
        ダミーは直前のフレームと同じ縦横比で作る（検出器は入力のサイズが変わると作り直すため，4:3 のカメラで
        16:9 のダミーを流すと，ダミーと次のフレームで 2 回作り直していた）．深度推定と録画には使わない."""
        w, h = self.frame_size
        iw = INFERENCE_WIDTH
        ih = max(2, int(round(h * iw / w)))
        self.process(np.zeros((ih, iw, 3), np.uint8), 0, dummy=True)
        self.reset_timing()

    def process(self, bgr: np.ndarray, timestamp_ms: int, dummy: bool = False,
                render: bool | Callable[[], bool] = True):
        """フレーム（BGR）を処理して Processed を返す．dummy は prepare のダミー（深度推定・録画・入力サイズの記録をしない）．
        render が偽なら表示用の画像（image，tiles，overlay，depth_view）を作らない（動画の処理で表示しないフレーム．
        検出・指標・録画は同じ）．関数なら検出の後（描く直前）に呼んで決める（GUI が前の結果を受け取るのを
        検出の間まで待てるように．作ったかは Processed.rendered）."""
        if bgr is None or bgr.ndim != 3 or bgr.shape[0] < 2 or bgr.shape[1] < 2:
            raise ValueError(f"invalid frame: {None if bgr is None else bgr.shape}")
        h, w = bgr.shape[:2]
        iw = INFERENCE_WIDTH
        ih = max(1, int(round(h * iw / w)))
        if max(iw, ih) >= MAX_DETECTION_SIDE:
            # 極端に縦長の画像（幅 640 で高さ 32767 以上）．全モードで検出も深度推定も録画もせず，入力のサイズも覚えない
            # （覚えると prepare のダミーが同じ大きさになり落ちる）．ライブは Worker.failed，動画の処理は中止になる
            raise ValueError(f"画像が大きすぎて検出できません（{w}×{h}．検出に使う画像 {iw}×{ih}）")
        small = cv2.resize(bgr, (iw, ih), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        with self.lock:
            depth = None if dummy else self._depth_for(bgr, timestamp_ms)
            frame = self.detector.detect(rgb, timestamp_ms, depth)
            if not dummy:
                self.depth_used = depth is not None
                self._depth_needed = D.crops_overlap([p.bbox for p in frame.numbered_people() if p.bbox is not None])
                self.frame_size = (w, h)
            frame.timestamp_ms = timestamp_ms   # 単調補正された値ではなく元の時刻を記録する
            metrics = M.compute(frame, self.previous)
            self.previous = frame
            # 人物番号ごとの指標（速度は同じ番号の前フレームとの差．前フレームにいなければ出ない）．
            # 人どうしで比べられるよう，位置と向きの指標は正規化した座標から出す
            slot_metrics, by_slot = {}, {}
            for p in frame.numbered_people():
                f = Frame(timestamp_ms=timestamp_ms, person=p)
                slot_metrics[p.slot] = M.compute(f, self.previous_by_slot.get(p.slot), aspect=w / h)
                by_slot[p.slot] = f
            self.previous_by_slot = by_slot
            if callable(render):
                render = bool(render())
            style = self.live_style if render else "hidden"
            if style == "hidden":
                image = None
            elif style == "raw":
                image = bgr
            elif style == "skeleton":
                image = renderer.compose(frame, None, (w, h), self.draw_options)
            else:
                image = renderer.compose(frame, bgr, (w, h), self.draw_options)
            tiles, overlay, depth_view = [], None, None
            if style != "hidden" and self.depth_enabled and not is_multi(self.mode):
                depth_view = self._latest_depth_view(depth)
            if style != "hidden":
                people = frame.numbered_people()
                if self.mode == MODE_OVERLAY:
                    # 全体映像の枠だけを出す（Box の画像は使わない）．重ね合わせはマス 2 つ（全体映像＋重ね合わせ）
                    tiles = [renderer.Tile(q.slot, q.bbox, None, q.distance_m) for q in people if q.bbox is not None]
                    aspect = self.tile_aspects.get(2, renderer.TILE_ASPECT)
                    overlay = renderer.overlay_view(people, w / h, self.reference_slot, aspect, self.draw_options)
                else:
                    count = 1 + max((q.slot for q in people), default=0)
                    aspect = self.tile_aspects.get(count, renderer.TILE_ASPECT)
                    tiles = renderer.person_tiles(people, bgr, (w, h), style, self.draw_options, aspect)
            recording_error = None
            if self._pending_recording is not None and not dummy:
                # 録画のサイズはこのフレームのサイズ（前の入力のサイズを使わないように）
                root, stem, multi = self._pending_recording
                self._pending_recording = None
                try:
                    self.recorder = Recorder(root, stem, (w, h), self.fps_hint, multi)
                except Exception as e:
                    recording_error = f"{type(e).__name__}: {e}"
            recording_stopped = None
            if self.recorder is not None and not dummy:
                self.recorder.depth_on |= self.depth_enabled    # 1 人モードの距離と肩幅（{stem}_depth.json）を書くか
                try:
                    self.recorder.append(frame, bgr, metrics)
                except Exception as e:
                    # 書き出しに失敗したら録画を止める（続けると動画と CSV・JSON の行がずれていく）．
                    # それまでのフレームは閉じて残し，開始の失敗と同じく recording_error で知らせる
                    # （stop_recording はこのロックを取るので使わない）
                    r, self.recorder = self.recorder, None
                    recording_error = f"{type(e).__name__}: {e}"
                    if r.frame_count:
                        r.finish()          # 閉じるのに失敗しても例外にはせず finish_error に残す
                        recording_stopped = r
                        if r.finish_error:
                            recording_error += f"（閉じるのにも失敗: {r.finish_error}）"
                    else:
                        try:
                            r.discard()     # 1 フレームも書けなかった（始められなかったのと同じ）
                        except Exception as e2:
                            recording_error += f"（後片付けにも失敗: {type(e2).__name__}: {e2}）"
            recorded = self.recorder.frame_count if self.recorder else 0
            accel, depth_status = self.detector.accel, self.depth_status
        return Processed(image, frame, metrics, recorded, tiles=tiles, slot_metrics=slot_metrics, overlay=overlay,
                         depth_view=depth_view, recording_error=recording_error, recording_stopped=recording_stopped,
                         accel=accel, depth_status=depth_status, rendered=bool(render))

    def start_recording(self, output_root: Path, stem: str, multi_person: bool = False):
        """録画を予約する．Recorder は次に処理するフレームで，そのフレームのサイズで作る
        （作れなかったら，そのフレームの Processed.recording_error に理由が入る）."""
        with self.lock:
            self._pending_recording = (Path(output_root), stem, multi_person)

    def stop_recording(self) -> Recorder | None:
        """録画を止めて書き出しを閉じる．まだ 1 フレームも記録していなければ（予約だけなら）None."""
        with self.lock:
            r, self.recorder = self.recorder, None
            self._pending_recording = None
        if r is not None:
            r.finish()
        return r

    def release_depth_model(self):
        """動画の処理用の深度推定のモデルを捨てる（処理の後もメモリ（GPU）に残さない）."""
        with self.lock:
            self._depth_model = None

    def close(self, timeout: float = 10.0):
        self.stop_recording()
        with self.lock:
            self.detector.close()
            self._depth_model = None
            if self._depth_async is not None:
                self._closed_estimators.append(self._depth_async)
                self._depth_async = None
            estimators, self._closed_estimators = self._closed_estimators, []
        # 深度推定のスレッドが終わるのを待つ（ロックの外で．推定中ならそれが終わるまで）
        deadline = time.monotonic() + timeout
        for e in estimators:
            if not e.close(max(0.0, deadline - time.monotonic())):
                print("深度推定のスレッドが終わらないまま閉じます", file=sys.stderr, flush=True)
