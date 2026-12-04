"""深度推定（Apple Depth Pro 2）によるサイドカーの補助（全モード）．任意（uv sync --extra depth）で，既定はオフ．

Python 版（python/motionlandmarker/depth.py）の移植．定数と計算は Python 版と揃える（変えるときは両方を直す）．

Depth Pro 2（https://github.com/apple-aiml-research/ml-depth-pro-2）は 1 枚の画像から画素ごとの距離
（カメラの光軸方向の奥行き，メートル）とカメラの焦点距離を推定する．学習済みの重みは
Apple Machine Learning Research Model License で「非営利の研究目的に限る」．重みは初回の推定時に
torch.hub のキャッシュ（~/.cache/torch/hub/checkpoints）へ自動でダウンロードされ，アプリ（.app）には含めない．
"Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement."

使うかどうかの切り替え（ライセンスの都合で，使えない場面では確実に止められるように）:
- 入れない：アプリは「深度（研究用）」を初めてオンにしたときだけ uv sync --extra depth を行う（既定では入らない）
- 入れても既定はオフ：アプリが制御メッセージで指示したときだけ使う（landmarker.py の DEPTH_CONTROL）
- 環境全体で禁止：環境変数 ML_DEPTH=off（0 / false / no も可）を設定すると，入っていても使わない
  （アプリは UserDefaults の depthDisabled が立っているときもサイドカーに ML_DEPTH=off を渡す）

使い方:
- 複数人モードの人物ごとの切り出し（mask_crop）：Holistic に渡す切り出しのうち，他の人の枠の中にある，その人より
  明らかに奥の画素（後ろの人）と，手前で重なっている別の人の画素を塗りつぶす．
- 1 人モードの画面全体（mask_behind）：本人の直前の姿勢から，本人より明らかに奥の画素を塗りつぶす（後ろを通った人を
  拾わないように．本人の手が届く範囲は塗らない）．効果は検証中なので，既定では使わない（アプリの設定で切り替える）．
- 体の大きさと距離（torso_geometry）：両肩とその下の胸の範囲の画素を 3 次元に戻して平面を当てはめ，
  両肩の画素を通る視線と平面の交点から，肩幅（m）とカメラからの距離（m）を出す．

カメラは主点が画像の中心のピンホールとみなす．座標は x 右・y 下・z 奥（光軸方向）．

カメラ映像では推定が 1 枚 160〜250 ms 程度かかるので，DepthEstimator が別のスレッドで最新のフレームだけを
間隔をあけて推定し，MAX_AGE_MS より古い結果は使わない．動画の処理では DepthModel で毎フレーム同期して推定する．
PyTorch の MPS（Apple の GPU）は複数のスレッドから同時に使えない（Metal のエラーで落ちる）ので，深度推定を一度でも
使ったあとの MPS では，YOLO と深度推定が gpu_lock で順番に GPU を使う．
重みのダウンロードと読み込みは CPU で行い，GPU への転送だけをロックの中で行う（その間カメラ映像が止まらないように）．
depth_pro_2 は読み込み時に av を読み込むが，av は OpenCV と同じ FFmpeg を別に同梱していて同じプロセスで重複するため，
読み込み時だけ空のモジュールで代用する（_import_depth_pro_2）．
"""
from __future__ import annotations

import contextlib
import math
import sys
import threading
import time
import types
from dataclasses import dataclass
from functools import partial

import cv2
import numpy as np

MODEL = "depthpro2-s"       # 最も小さいモデル（24M パラメータ，重み 97 MB）
DEPTH_WIDTH = 640           # 推定に渡す画像の幅（縦横比は保つ）
INTERVAL_MS = 500           # カメラ映像で深度を推定する間隔（GPU を YOLO と分け合うため間引く）
IDLE_INTERVAL_MS = 3000     # 人どうしの切り出しが重なっていないときの間隔（距離の更新だけに使う）
SINGLE_INTERVAL_MS = 500    # 1 人モードの間隔（YOLO を使わないので GPU の取り合いは無い．後ろの人の塗りつぶしに使う）
CROP_MARGIN = 0.25          # 切り出しの余白（landmarker.MultiDetector.CROP_MARGIN と同じ）
MAX_AGE_MS = 1000           # これより古い深度マップは使わない（カメラ映像．間隔＋推定時間より長く）
MAX_DEPTH_M = 50.0          # これより遠い（空など無限遠を含む）画素は無効とする

# 切り出しの塗りつぶし（mask_crop）
FAR_MARGIN_M = 0.5          # その人の深度よりこれ以上奥（かつ距離の 15% 以上奥）は背景とみなす
FAR_MARGIN_RATIO = 0.15
OCCLUDER_BAND_M = 0.35      # 別の人の深度 ±これ以内の画素はその人の体とみなす
OCCLUDER_AHEAD_M = 0.3      # 別の人がこれ以上手前にいるときだけ，その人の体を塗りつぶす
EDGE_KEEP = 0.03            # 塗りつぶす範囲を出力画像の幅のこの割合だけ縮める（深度の輪郭はぼやけるので，
                            # 指先や手の縁を背景と見なして消さないよう，人の輪郭のまわりを残す）

# 1 人モードの後ろの人の塗りつぶし（mask_behind）
KEEP_PAD_SHOULDER = 1.0     # 本人の直前の姿勢の範囲を，肩幅（画像上）のこの倍だけ広げた枠の中は塗らない（手が届く範囲）
KEEP_PAD_MIN = 0.05         # 広げる幅の下限（出力画像の幅に対する割合）

# 胸の平面（torso_geometry）
CHEST_DROP = 0.6            # 胸の範囲：両肩から肩幅（画像上）の 0.6 倍だけ下まで
CHEST_SHRINK = 0.15         # 胸の範囲を中心へ縮める割合（輪郭の画素を避ける）
MIN_PLANE_PIXELS = 60
MAX_PLANE_RESIDUAL_M = 0.05
SHOULDER_RANGE_M = (0.2, 0.7)   # 肩幅がこの範囲外なら平面の当てはめが外れたとみなす

# 1 人モードの深度の画像（preview．プレビュー映像の右に出す）
PREVIEW_WIDTH = 320         # 幅（縦横比は保つ）
PREVIEW_QUALITY = 80        # JPEG の品質
PREVIEW_PERCENTILES = (2, 98)   # 有効な画素の深度のこの範囲（近〜遠）を色の範囲にする
PREVIEW_INVALID_BGR = (40, 40, 40)  # 深度の無い画素（NaN・空など）の色（暗い灰色）


@dataclass
class DepthMap:
    """1 フレームの深度マップ．depth は (h, w) の m（無効は NaN），f_px はこの解像度での焦点距離（画素）."""
    depth: np.ndarray
    f_px: float
    timestamp_ms: int

    @property
    def size(self) -> tuple[int, int]:
        return self.depth.shape[1], self.depth.shape[0]

    def region(self, box: tuple[float, float, float, float]) -> np.ndarray:
        """正規化した (x, y, w, h) の範囲の深度（無効を含む）."""
        w, h = self.size
        x1, y1 = int(max(0, box[0] * w)), int(max(0, box[1] * h))
        x2, y2 = int(min(w, (box[0] + box[2]) * w)), int(min(h, (box[1] + box[3]) * h))
        return self.depth[y1:y2, x1:x2]

    def person_depth(self, bbox: tuple[float, float, float, float]) -> float | None:
        """人物の枠の胴体の中央（横は中央 40%，縦は上から 20〜50%）の深度の中央値．取れなければ None."""
        x, y, bw, bh = bbox
        d = self.region((x + bw * 0.3, y + bh * 0.2, bw * 0.4, bh * 0.3))
        d = d[np.isfinite(d)]
        return float(np.median(d)) if d.size else None

    def backproject(self, u: np.ndarray, v: np.ndarray, z: np.ndarray) -> np.ndarray:
        """深度マップの画素 (u, v) と奥行き z [m] → カメラ座標 (N, 3) [m]."""
        w, h = self.size
        return np.stack([(u - w / 2) * z / self.f_px, (v - h / 2) * z / self.f_px, z], axis=1)


_GPU_LOCK = threading.Lock()
_gpu_lock_on = False


def enable_gpu_lock():
    """深度推定を使い始める前に，YOLO と同じスレッドから呼ぶ（YOLO の処理の途中でロックが有効にならないように）."""
    global _gpu_lock_on
    _gpu_lock_on = True


@contextlib.contextmanager
def _mps_section():
    with _GPU_LOCK:
        try:
            yield
        finally:
            # MPS の処理は非同期なので，ロックを離す前に終わらせる（離した後に別のスレッドの処理と重ならないように）
            import torch
            torch.mps.synchronize()


def gpu_lock(device: str):
    """深度推定を使い始めたあとの MPS だけ GPU を順番に使うためのロック（CUDA や CPU，深度推定を使わないときは何もしない）."""
    return _mps_section() if _gpu_lock_on and str(device).startswith("mps") else contextlib.nullcontext()


def _default_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _import_depth_pro_2():
    """depth_pro_2 は読み込み時に av（動画の読み書き．ここでは使わない）を読み込む．av は OpenCV と同じ FFmpeg の
    ライブラリを別に同梱していて，同じプロセスに両方を読み込むと macOS で重複の警告が出て不安定になりうるので，
    av がまだ読み込まれていなければ空のモジュールで代用する（create_model_and_transforms と推定は av を使わない）."""
    stub = None
    if "av" not in sys.modules:
        stub = sys.modules["av"] = types.ModuleType("av")
    try:
        from depth_pro_2 import create_model_and_transforms
    finally:
        if stub is not None and sys.modules.get("av") is stub:
            del sys.modules["av"]
    return create_model_and_transforms


def crops_overlap(boxes: list[tuple[float, float, float, float]], margin: float = CROP_MARGIN) -> bool:
    """ある人の切り出し（枠に余白を足した範囲）に別の人の枠が入るか（塗りつぶしが要るか）．
    骨格が取れた人の枠だけで判断するので，Holistic が外れた人が写り込んでいても頻繁な推定には切り替わらない."""
    for i, (x, y, w, h) in enumerate(boxes):
        cx1, cy1, cx2, cy2 = x - w * margin, y - h * margin, x + w * (1 + margin), y + h * (1 + margin)
        for j, (bx, by, bw, bh) in enumerate(boxes):
            if i != j and bx < cx2 and bx + bw > cx1 and by < cy2 and by + bh > cy1:
                return True
    return False


def _clean(depth: np.ndarray) -> np.ndarray:
    d = depth.astype(np.float32, copy=True)
    d[~np.isfinite(d) | (d <= 0) | (d > MAX_DEPTH_M)] = np.nan
    return d


class DepthModel:
    """Depth Pro 2 の推定（同期）．焦点距離は最初の推定を覚えて使い回す（毎回の画角推定を省く）."""

    def __init__(self, model: str = MODEL):
        create_model_and_transforms = _import_depth_pro_2()
        import torch
        from depth_pro_2.model import to_normalized_tensor
        device = torch.device(_default_device())
        precision = torch.float32 if device.type == "cpu" else torch.bfloat16     # depth_pro_2 の既定と同じ
        # 重みのダウンロード（初回）と読み込みは CPU で（時間がかかるのでロックの外で）．GPU への転送だけロックの中で
        self.model, _ = create_model_and_transforms(model, device="cpu", precision=precision)
        with gpu_lock(str(device)):
            self.model = self.model.to(device).eval()
        self.transform = partial(to_normalized_tensor, device=device)
        self.f_px_full: float | None = None     # 元の画像の幅に対する焦点距離（画素．縮小率に応じて換算する）
        self.full_width: int | None = None

    @property
    def device(self) -> str:
        return str(next(self.model.parameters()).device)

    def estimate(self, bgr: np.ndarray, timestamp_ms: int) -> DepthMap:
        h, w = bgr.shape[:2]
        dw = min(DEPTH_WIDTH, w)
        dh = max(1, int(round(h * dw / w)))
        small = cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA) if dw != w else bgr
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        if self.full_width != w:
            self.f_px_full, self.full_width = None, w
        f_px = None if self.f_px_full is None else self.f_px_full * dw / w
        with gpu_lock(self.device):
            out = self.model.infer(self.transform(rgb), f_px=f_px)
            f = float(out["focallength_px"])
            depth = out["depth"].float().cpu().numpy()
        if self.f_px_full is None:
            self.f_px_full = f * w / dw
        return DepthMap(_clean(depth), f, timestamp_ms)

    def reset_focal(self):
        """覚えている焦点距離を捨てる（カメラの切り替え．次の推定で推定し直す）．推定と同じスレッドで呼ぶこと."""
        self.f_px_full, self.full_width = None, None


class DepthEstimator:
    """カメラ映像用：別のスレッドで最新のフレームだけを推定する（推定中に来たフレームは最新のもの以外捨てる）."""

    def __init__(self, model: str = MODEL):
        self._model_name = model
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending: tuple[np.ndarray, int] | None = None
        self._latest: DepthMap | None = None
        self._stop = False
        self.error: str | None = None
        self.device = ""
        self.last_ms = 0.0          # 直近の推定にかかった時間
        self.interval_ms = INTERVAL_MS  # 推定の間隔（landmarker.DepthRunner がモードに応じて変える）
        self._camera_generation = 0     # カメラの切り替えの回数（forget_camera）
        self._forget_focal = False      # 次の推定の前にモデルの焦点距離を捨てる（推定のスレッドで捨てる）
        self._thread = threading.Thread(target=self._run, name="depth", daemon=True)
        self._thread.start()

    def submit(self, bgr: np.ndarray, timestamp_ms: int):
        with self._cond:
            self._pending = (bgr, timestamp_ms)
            self._cond.notify()

    def forget_camera(self):
        """カメラの切り替え：覚えている焦点距離と前のカメラの深度マップ・待っているフレームを捨てる．
        焦点距離は推定のスレッドが次の推定の前に捨てる（推定中に捨てると，その推定の終わりに前のカメラの焦点距離を
        覚え直すため）．推定中だった前のカメラのフレームの結果も使わない."""
        with self._cond:
            self._camera_generation += 1
            self._forget_focal = True
            self._pending = None
            self._latest = None

    def latest(self, now_ms: int) -> DepthMap | None:
        """now_ms から見て MAX_AGE_MS 以内の深度マップ．無ければ None."""
        with self._lock:
            d = self._latest
        if d is None or now_ms - d.timestamp_ms > MAX_AGE_MS or now_ms < d.timestamp_ms - MAX_AGE_MS:
            return None
        return d

    def close(self, timeout: float | None = None) -> bool:
        """推定のスレッドを止める．timeout を渡したら終わるまで（最長 timeout 秒）待つ（終わったら True）．
        推定中・モデルの読み込み中はそれが終わってから止まる（Python 版 depth.DepthEstimator と同じ）."""
        with self._cond:
            self._stop = True
            self._cond.notify()
        if timeout is not None:
            self._thread.join(timeout)
        return not self._thread.is_alive()

    def alive(self) -> bool:
        """推定のスレッドがまだ動いているか."""
        return self._thread.is_alive()

    def _run(self):
        try:
            model = DepthModel(self._model_name)
            self.device = model.device
        except Exception as e:      # 依存関係や重みのダウンロードの失敗．深度なしで続ける
            self.error = f"{type(e).__name__}: {e}"
            print("深度推定を使えません:", self.error, file=sys.stderr, flush=True)
            return
        while True:
            with self._cond:
                while self._pending is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                bgr, ts = self._pending
                self._pending = None
                generation = self._camera_generation
                forget, self._forget_focal = self._forget_focal, False
            if forget:
                model.reset_focal()
            t = time.monotonic()
            try:
                d = model.estimate(bgr, ts)
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
                print("深度推定に失敗しました:", self.error, file=sys.stderr, flush=True)
                continue
            self.last_ms = (time.monotonic() - t) * 1000
            with self._lock:
                if generation != self._camera_generation:
                    continue        # 推定中にカメラが切り替わった（前のカメラのフレーム．焦点距離は次の推定の前に捨てる）
                self._latest = d
            # GPU を YOLO と分け合うため，次の推定まで間を空ける（その間に来たフレームは最新のものだけ残る）
            time.sleep(max(0.0, self.interval_ms / 1000 - self.last_ms / 1000))


def disabled_by_env() -> bool:
    """環境変数 ML_DEPTH で深度推定を禁止しているか."""
    import os
    return os.environ.get("ML_DEPTH", "").strip().lower() in ("off", "0", "false", "no")


def unavailable_reason() -> str | None:
    """深度推定を使えない理由（使えるなら None）．depth_pro_2 は読み込まずに調べる."""
    import importlib
    import importlib.util
    if disabled_by_env():
        return "環境変数 ML_DEPTH=off で無効にされています"
    # アプリは起動中のサイドカーの環境に後から depth_pro_2 を入れるので，探索のキャッシュを捨ててから調べる
    importlib.invalidate_caches()
    if importlib.util.find_spec("depth_pro_2") is None:
        return "depth_pro_2 が入っていません（uv sync --extra depth）"
    return None


def available() -> bool:
    return unavailable_reason() is None


# ---------------------------------------------------------------- 人物ごとの切り出し

def mask_crop(dm: DepthMap, crop: tuple[int, int, int, int], frame_size: tuple[int, int],
              own: tuple[tuple[float, float, float, float], float],
              others: list[tuple[tuple[float, float, float, float], float]],
              out_size: tuple[int, int]) -> np.ndarray:
    """切り出し（元画像の画素 (x1, y1, x2, y2)）のうち塗りつぶす画素の真偽 (out_h, out_w) を返す．

    own は（その人の枠（正規化），深度 m），others は他の人の（枠，深度）．塗りつぶすのは他の人の枠の中だけで，
    その中の次の画素（深度の無い画素は塗りつぶさない）:
    - 後ろの人・背景：その人の深度より max(FAR_MARGIN_M, 距離 × FAR_MARGIN_RATIO) 以上奥
    - 手前で重なる別の人：その別の人の深度 ±OCCLUDER_BAND_M 以内（別の人が OCCLUDER_AHEAD_M 以上手前のとき）
    他の人の枠の外は触らない（背景を消すと遠くの人の手が見つかりにくくなった．塗りつぶしが要るのは他の人が
    写り込む所だけ）．
    """
    W, H = frame_size
    dw, dh = dm.size
    x1, y1, x2, y2 = crop
    sx, sy = dw / W, dh / H
    u1, v1 = int(np.clip(math.floor(x1 * sx), 0, dw - 1)), int(np.clip(math.floor(y1 * sy), 0, dh - 1))
    u2, v2 = int(np.clip(math.ceil(x2 * sx), u1 + 1, dw)), int(np.clip(math.ceil(y2 * sy), v1 + 1, dh))
    d = cv2.resize(dm.depth[v1:v2, u1:u2], out_size, interpolation=cv2.INTER_NEAREST)
    _, own_d = own
    ow, oh = out_size
    mask = np.zeros((oh, ow), bool)
    far = own_d + max(FAR_MARGIN_M, own_d * FAR_MARGIN_RATIO)
    with np.errstate(invalid="ignore"):
        for (bx, by, bw, bh), od in others:
            # 別の人の枠を出力画像の座標へ
            px1 = int(round((bx * W - x1) / (x2 - x1) * ow)); px2 = int(round(((bx + bw) * W - x1) / (x2 - x1) * ow))
            py1 = int(round((by * H - y1) / (y2 - y1) * oh)); py2 = int(round(((by + bh) * H - y1) / (y2 - y1) * oh))
            px1, px2 = max(0, px1), min(ow, px2)
            py1, py2 = max(0, py1), min(oh, py2)
            if px2 <= px1 or py2 <= py1:
                continue
            sub = d[py1:py2, px1:px2]
            m = sub > far
            if od <= own_d - OCCLUDER_AHEAD_M:
                m |= np.abs(sub - od) <= OCCLUDER_BAND_M
            mask[py1:py2, px1:px2] |= m
    k = int(round(ow * EDGE_KEEP))
    if k >= 1 and mask.any():
        mask = cv2.erode(mask.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)).astype(bool)
    return mask


def mask_behind(dm: DepthMap, pose: np.ndarray, extra: np.ndarray | None, out_size: tuple[int, int]) -> np.ndarray | None:
    """1 人モード：画面全体のうち，本人より明らかに奥の画素（後ろを通る人や背景）の真偽 (out_h, out_w) を返す．

    pose は本人の直前のフレームの姿勢（画像の正規化座標 (33, 4)），extra は直前の手などの点（正規化 (N, 2+)）．
    本人の深度は今の深度マップの胸の範囲から取り，その深度より max(FAR_MARGIN_M, 距離 × FAR_MARGIN_RATIO) 以上奥を塗る．
    ただし本人の姿勢と手の範囲を肩幅の KEEP_PAD_SHOULDER 倍だけ広げた枠（手が届く範囲）の中は塗らない
    （複数人モードで背景全体を塗ると遠くの人の手が見つかりにくくなったため，本人のまわりには触らない）．
    深度の無い画素は塗らず，塗る範囲は EDGE_KEEP だけ縮める．本人の深度が取れなければ None（塗らない）．
    """
    own_d = chest_depth(dm, pose)
    if own_d is None:
        return None
    ow, oh = out_size
    d = cv2.resize(dm.depth, out_size, interpolation=cv2.INTER_NEAREST)
    far = own_d + max(FAR_MARGIN_M, own_d * FAR_MARGIN_RATIO)
    with np.errstate(invalid="ignore"):
        mask = d > far
    pts = pose[:, :2]
    if extra is not None and len(extra):
        pts = np.concatenate([pts, extra[:, :2]])
    pts = np.clip(pts, 0.0, 1.0) * (ow, oh)
    shoulder_px = float(np.hypot((pose[11, 0] - pose[12, 0]) * ow, (pose[11, 1] - pose[12, 1]) * oh))
    pad = max(KEEP_PAD_SHOULDER * shoulder_px, KEEP_PAD_MIN * ow)
    x1, y1 = (pts.min(axis=0) - pad).astype(int)
    x2, y2 = np.ceil(pts.max(axis=0) + pad).astype(int)
    mask[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = False
    k = int(round(ow * EDGE_KEEP))
    if k >= 1 and mask.any():
        mask = cv2.erode(mask.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)).astype(bool)
    return mask


# ---------------------------------------------------------------- 胸の平面

@dataclass
class Torso:
    """胸の平面から求めた体の向きと大きさ."""
    yaw_deg: float              # 体の向き（MediaPipe のワールド座標と同じ定義：左肩 − 右肩 の atan2(z, x)）
    shoulder_m: float           # 肩幅 [m]
    distance_m: float           # カメラから両肩の中点までの奥行き [m]
    shoulders: np.ndarray       # (2, 3) 左肩・右肩のカメラ座標 [m]
    inliers: int
    residual_m: float


def _chest_pixels(dm: DepthMap, pose: np.ndarray):
    """両肩から下の胸の範囲（輪郭を避けて縮めた四角形）の画素．(左肩, 右肩, u, v, 深度) か None."""
    if len(pose) < 13 or pose[11, 3] < 0.5 or pose[12, 3] < 0.5:
        return None
    w, h = dm.size
    ls = np.array([pose[11, 0] * w, pose[11, 1] * h])
    rs = np.array([pose[12, 0] * w, pose[12, 1] * h])
    width2d = float(np.linalg.norm(ls - rs))
    if width2d < 4:
        return None
    down = np.array([0.0, width2d * CHEST_DROP])
    quad = np.array([ls, rs, rs + down, ls + down])
    c = quad.mean(axis=0)
    quad = c + (quad - c) * (1 - CHEST_SHRINK)
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(quad).astype(np.int32)], 1)
    vs, us = np.nonzero(m)
    return ls, rs, us, vs, dm.depth[vs, us]


def chest_depth(dm: DepthMap, pose: np.ndarray) -> float | None:
    """胸の範囲の深度の中央値（m）．取れなければ None（胸の平面が当てはまらないときの距離の代わり）."""
    chest = _chest_pixels(dm, pose)
    if chest is None:
        return None
    z = chest[4][np.isfinite(chest[4])]
    return float(np.median(z)) if z.size >= MIN_PLANE_PIXELS / 4 else None


def torso_geometry(dm: DepthMap, pose: np.ndarray) -> Torso | None:
    """pose（画像の正規化座標 (33, 4)）から胸の範囲を決めて平面を当てはめる．取れなければ None."""
    chest = _chest_pixels(dm, pose)
    if chest is None:
        return None
    ls, rs, us, vs, z = chest
    w, h = dm.size
    ok = np.isfinite(z)
    if ok.sum() < MIN_PLANE_PIXELS:
        return None
    P = dm.backproject(us[ok].astype(np.float64), vs[ok].astype(np.float64), z[ok].astype(np.float64))
    plane = _fit_plane(P)
    if plane is None:
        return None
    n, d0, inliers, residual = plane
    if inliers < MIN_PLANE_PIXELS or residual > MAX_PLANE_RESIDUAL_M:
        return None
    # 両肩の画素を通る視線と平面の交点
    shoulders = []
    for u, v in (ls, rs):
        ray = np.array([(u - w / 2) / dm.f_px, (v - h / 2) / dm.f_px, 1.0])
        denom = float(n @ ray)
        if abs(denom) < 1e-6:
            return None
        t = -d0 / denom
        if t <= 0:
            return None
        shoulders.append(ray * t)
    L, R = shoulders
    s = L - R
    if not SHOULDER_RANGE_M[0] <= float(np.linalg.norm(s)) <= SHOULDER_RANGE_M[1]:
        return None
    return Torso(math.degrees(math.atan2(s[2], s[0])), float(np.linalg.norm(s)), float((L[2] + R[2]) / 2),
                 np.array(shoulders), inliers, residual)


def _fit_plane(P: np.ndarray) -> tuple[np.ndarray, float, int, float] | None:
    """最小二乗で平面 n·x + d = 0 を当てはめ，外れ値（残差が中央値の 3 倍かつ 3 cm 超）を除いてもう一度当てはめる."""
    sel = np.ones(len(P), bool)
    for _ in range(2):
        Q = P[sel]
        if len(Q) < 3:
            return None
        c = Q.mean(axis=0)
        _, _, vt = np.linalg.svd(Q - c, full_matrices=False)
        n = vt[2]
        d0 = -float(n @ c)
        r = np.abs(P @ n + d0)
        thr = max(0.03, 3 * float(np.median(r[sel])))
        sel = r <= thr
    return n, d0, int(sel.sum()), float(np.sqrt(np.mean(r[sel] ** 2)))


# ---------------------------------------------------------------- 深度の画像（1 人モードの表示用）

def colorize(depth: np.ndarray) -> tuple[np.ndarray, float, float] | None:
    """深度マップ (h, w)（m．無効は NaN）→（色を付けた BGR 画像 (h, w, 3)，近 m，遠 m）．有効な画素が無ければ None.

    有効な画素（有限）の深度の 2〜98 パーセンタイルを 0〜1 に正規化し，近いほど 1 になるよう反転して
    COLORMAP_TURBO で色を付ける（近い = 赤・黄，遠い = 青）．無効な画素は PREVIEW_INVALID_BGR."""
    valid = np.isfinite(depth)
    if not valid.any():
        return None
    near, far = (float(v) for v in np.percentile(depth[valid], PREVIEW_PERCENTILES))
    t = np.zeros(depth.shape, np.float32)
    with np.errstate(invalid="ignore"):
        t[valid] = (depth[valid] - near) / max(far - near, 1e-6)
    v = np.round((1.0 - np.clip(t, 0.0, 1.0)) * 255).astype(np.uint8)
    bgr = cv2.applyColorMap(v, cv2.COLORMAP_TURBO)
    bgr[~valid] = PREVIEW_INVALID_BGR
    return bgr, near, far


def preview_jpeg(dm: DepthMap) -> tuple[bytes, list[float]] | None:
    """深度マップ →（幅 PREVIEW_WIDTH に縮めた色付きの JPEG，[近 m，遠 m]（小数 2 桁））．作れなければ None."""
    c = colorize(dm.depth)
    if c is None:
        return None
    bgr, near, far = c
    h, w = bgr.shape[:2]
    if w != PREVIEW_WIDTH:
        size = (PREVIEW_WIDTH, max(1, int(round(h * PREVIEW_WIDTH / w))))
        bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA if w > PREVIEW_WIDTH else cv2.INTER_LINEAR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_QUALITY])
    if not ok:
        return None
    return buf.tobytes(), [round(near, 2), round(far, 2)]


# ---------------------------------------------------------------- 自己チェック（depth_pro_2 も torch も使わない）

def selftest() -> int:
    """純粋な計算（塗りつぶし，胸の平面，禁止スイッチ）を合成した深度マップで確かめる．カメラの切り替えの制御メッセージ
    （landmarker.serve）も偽の検出器で確かめる．失敗の数を返す.
    `uv run python depth_assist.py --selftest`（depth_pro_2 が入っていなくても動く）."""
    import os
    failures = 0

    def check(ok: bool, what: str):
        nonlocal failures
        print(("ok   " if ok else "FAIL ") + what)
        failures += 0 if ok else 1

    W, H, F = 640, 360, 500.0
    # 正面を向いた胸の平面（z = 2 m）．肩幅 0.4 m → 画像上 0.4 * F / 2 = 100 px
    depth = np.full((H, W), 5.0, np.float32)            # 背景 5 m
    depth[100:300, 270:370] = 2.0                       # 本人（胸から下）
    dm = DepthMap(depth, F, 0)
    pose = np.zeros((33, 4))
    pose[:, 3] = 1.0
    pose[:, 0], pose[:, 1] = 320 / W, 150 / H
    pose[11, :2] = (370 / W, 120 / H)     # 本人の左肩（画像の右）
    pose[12, :2] = (270 / W, 120 / H)
    tg = torso_geometry(dm, pose)
    check(tg is not None and abs(tg.distance_m - 2.0) < 0.02 and abs(tg.shoulder_m - 0.4) < 0.02,
          f"胸の平面：距離 2 m・肩幅 0.4 m（{tg and round(tg.distance_m, 3)}, {tg and round(tg.shoulder_m, 3)}）")
    check(abs((chest_depth(dm, pose) or 0) - 2.0) < 1e-6, "胸の深度の中央値")
    narrow = pose.copy()
    narrow[11, 0] = 330 / W     # 肩幅 10 px → 0.04 m（範囲外）
    narrow[12, 0] = 320 / W
    check(torso_geometry(dm, narrow) is None, "肩幅が 0.2〜0.7 m の外なら捨てる")
    low = pose.copy()
    low[11, 3] = 0.1
    check(torso_geometry(dm, low) is None and chest_depth(dm, low) is None, "肩が見えなければ求めない")
    nan = DepthMap(np.full((H, W), np.nan, np.float32), F, 0)
    check(torso_geometry(nan, pose) is None, "深度の無い画素だけなら求めない")

    # 1 人モード：本人の手が届く範囲の外の，本人より奥の画素だけを塗る
    m = mask_behind(dm, pose, None, (W, H))
    check(m is not None and m.shape == (H, W), "mask_behind の大きさは出力画像と同じ")
    check(m is not None and m[20, 20] and m[340, 620], "本人から離れた奥の画素（背景・後ろの人）は塗る")
    check(m is not None and not m[150, 320] and not m[120, 200], "本人と手が届く範囲（肩幅だけ広げた枠）は塗らない")
    near = depth.copy()
    near[:, :100] = 2.2     # 本人とほぼ同じ深度（手前の人や本人の延長）は塗らない
    m2 = mask_behind(DepthMap(near, F, 0), pose, None, (W, H))
    check(m2 is not None and not m2[200, 50], "本人より明らかに奥でなければ塗らない")
    check(mask_behind(dm, low, None, (W, H)) is None, "本人の深度が取れなければ塗らない（None）")
    hands = np.array([[600 / W, 150 / H]])
    m3 = mask_behind(dm, pose, hands, (W, H))
    check(m3 is not None and not m3[150, 560], "直前の手の位置のまわりも塗らない")

    # 複数人モード：他の人の枠の中だけ塗る（後ろの人と，手前で重なる別の人）
    d = np.full((H, W), 6.0, np.float32)
    d[:, 100:300] = 2.0      # 本人
    d[:, 300:400] = 4.0      # 後ろの人
    d[:, 400:500] = 1.2      # 手前の人
    dm2 = DepthMap(d, F, 0)
    own = ((100 / W, 0.0, 200 / W, 1.0), 2.0)
    others = [((300 / W, 0.0, 100 / W, 1.0), 4.0), ((400 / W, 0.0, 100 / W, 1.0), 1.2)]
    mc = mask_crop(dm2, (0, 0, W, H), (W, H), own, others, (W, H))
    check(not mc[:, 120:280].any(), "本人の画素は塗らない")
    check(mc[180, 350] and mc[180, 450], "他の人の枠の中の後ろの人と手前で重なる人は塗る")
    check(not mc[180, 560], "他の人の枠の外は塗らない")
    check(crops_overlap([own[0], others[0][0]]) and not crops_overlap([(0.0, 0.0, 0.1, 0.5), (0.8, 0.0, 0.1, 0.5)]),
          "切り出しの重なり")

    # 深度の画像：近い画素は赤寄り，遠い画素は青寄り，無効な画素は暗い灰色．範囲は 2〜98 パーセンタイル
    g = np.tile(np.linspace(1.0, 6.0, W, dtype=np.float32), (H, 1))    # 左ほど近い
    g[:40, :40] = np.nan
    g[:40, -40:] = np.inf
    cz = colorize(g)
    check(cz is not None and cz[0].shape == (H, W, 3) and cz[0].dtype == np.uint8, "深度の画像の大きさ")
    if cz is not None:
        img, near, far = cz
        fin = g[np.isfinite(g)]
        check(abs(near - np.percentile(fin, 2)) < 1e-4 and abs(far - np.percentile(fin, 98)) < 1e-4,
              f"深度の画像の範囲は有効な画素の 2〜98 パーセンタイル（{near:.2f}〜{far:.2f} m）")
        xn, xf = W // 6, W - W // 6     # 近い側・遠い側（両端の色は TURBO では暗いので少し内側で見る）
        b, _, r = (int(v) for v in img[200, xn])
        check(r > 150 and r > b + 80, f"近い画素は赤寄り（BGR {tuple(int(v) for v in img[200, xn])}）")
        b, _, r = (int(v) for v in img[200, xf])
        check(b > 150 and b > r + 80, f"遠い画素は青寄り（BGR {tuple(int(v) for v in img[200, xf])}）")
        b, _, r = (int(v) for v in img[200, 2])
        b2, _, r2 = (int(v) for v in img[200, W - 3])
        check(r > b and b2 > r2, "端（範囲の外）も近い側は赤，遠い側は青")
        check(tuple(img[10, 10]) == PREVIEW_INVALID_BGR and tuple(img[10, W - 10]) == PREVIEW_INVALID_BGR,
              "NaN・無限大の画素は暗い灰色")
    check(colorize(np.full((H, W), np.nan, np.float32)) is None, "有効な画素が無ければ深度の画像を作らない")
    check(colorize(np.full((H, W), 2.0, np.float32)) is not None, "一様な深度でも作れる（範囲 0 で割らない）")
    pj = preview_jpeg(DepthMap(g, F, 0))
    if pj is not None:
        dec = cv2.imdecode(np.frombuffer(pj[0], np.uint8), cv2.IMREAD_COLOR)
        check(dec is not None and dec.shape[1] == PREVIEW_WIDTH and dec.shape[0] == round(H * PREVIEW_WIDTH / W),
              f"深度の画像は幅 {PREVIEW_WIDTH} px の JPEG（縦横比を保つ．{None if dec is None else dec.shape}）")
        check(len(pj[1]) == 2 and pj[1] == [round(pj[1][0], 2), round(pj[1][1], 2)] and pj[1][0] < pj[1][1],
              f"深度の範囲は [近, 遠]（小数 2 桁．{pj[1]}）")
    else:
        check(False, "深度の画像を JPEG にできない")

    # 禁止スイッチ
    saved = os.environ.get("ML_DEPTH")
    try:
        for v, want in (("off", True), ("0", True), ("FALSE", True), (" no ", True), ("on", False), ("", False)):
            os.environ["ML_DEPTH"] = v
            check(disabled_by_env() is want, f"ML_DEPTH={v!r} → 禁止 {want}")
        os.environ["ML_DEPTH"] = "off"
        check(unavailable_reason() is not None and "ML_DEPTH" in unavailable_reason(), "禁止なら使えない理由を返す")
    finally:
        if saved is None:
            os.environ.pop("ML_DEPTH", None)
        else:
            os.environ["ML_DEPTH"] = saved
    # カメラの切り替え（landmarker.py の制御メッセージ 4）：覚えている距離と肩幅（1 人・複数人の追跡 ID ごと）を捨てる
    try:
        _check_camera_changed(check)
    except Exception as e:
        check(False, f"カメラの切り替えのチェックを実行できない（{type(e).__name__}: {e}）")
    try:
        _check_tall_image(check)
    except Exception as e:
        check(False, f"縦長の画像のチェックを実行できない（{type(e).__name__}: {e}）")
    print("depth selftest:", "all passed" if failures == 0 else f"{failures} failed")
    return failures


def _check_camera_changed(check):
    """landmarker.serve に制御メッセージ 4 を送り，検出器の geometry を捨て，深度の焦点距離を推定し直させるかを確かめる
    （mediapipe を読み込むが，検出器・YOLO・depth_pro_2 は作らない）."""
    import io
    import json
    import struct
    import landmarker as L

    for cls in (L.SingleDetector, L.MultiDetector):
        d = cls.__new__(cls)    # __init__（Holistic・YOLO の読み込み）を通さない
        d.geometry = (1.5, 0.4, 10) if cls is L.SingleDetector else {1: (1.5, 0.4, 10), 2: (2.0, 0.38, 10)}
        d.clear_geometry()
        check(not d.geometry, f"{cls.__name__}.clear_geometry で覚えている距離と肩幅が残らない")

    class FakeDetector:
        def __init__(self):
            self.cleared = 0

        def clear_geometry(self):
            self.cleared += 1

        def close(self):
            pass

    class FakeDepth:
        on = True
        changed = 0

        def camera_changed(self):
            self.changed += 1

    for mode in (L.MODE_SINGLE, L.MODE_MULTI):
        made = []
        saved = L.create_detector
        L.create_detector = lambda m: made.append(FakeDetector()) or made[-1]
        try:
            msgs = b""
            if mode != L.MODE_SINGLE:
                msgs += struct.pack(">IQ", 0, mode)
            msgs += struct.pack(">IQ", 0, L.CAMERA_CHANGED_CONTROL)
            out, depth = io.StringIO(), FakeDepth()
            L.serve(io.BytesIO(msgs), out, depth)
        finally:
            L.create_detector = saved
        replies = [json.loads(s) for s in out.getvalue().splitlines()]
        check(depth.changed == 1 and made and made[-1].cleared == 1 and replies[-1] == {"mode": mode},
              f"カメラの切り替え（モード {mode}）：深度の焦点距離を推定し直し，検出器の距離と肩幅を捨てる"
              f"（焦点距離 {depth.changed} 回，geometry {made[-1].cleared if made else None} 回，応答 {replies[-1:]}）")



def _check_tall_image(check):
    """幅 640 未満で極端に縦長の画像（2×16000）は，幅 640 に拡大せずに空の結果と error を返すかを確かめる
    （landmarker.serve．拡大すると 640×5,120,000 になり巨大なメモリを使う）."""
    import io
    import json
    import struct
    import landmarker as L

    class FakeDetector:
        def detect(self, *args):
            raise AssertionError("検出しないはず")

        def close(self):
            pass

    ok, png = cv2.imencode(".png", np.zeros((16000, 2, 3), np.uint8))
    resized = []
    saved = L.create_detector, L.cv2.resize
    L.create_detector = lambda m: FakeDetector()
    L.cv2.resize = lambda img, size, **kw: resized.append(size) or saved[1](img, size, **kw)
    try:
        out = io.StringIO()
        L.serve(io.BytesIO(struct.pack(">IQ", len(png), 1) + png.tobytes()), out, None)
    finally:
        L.create_detector, L.cv2.resize = saved
    replies = [json.loads(s) for s in out.getvalue().splitlines()]
    check(ok and not resized and len(replies) == 2 and "error" in replies[-1] and replies[-1].get("t") == 1,
          f"幅 640 未満の極端に縦長の画像は拡大せずに空の結果と error を返す（拡大 {resized}，応答 {replies[-1:]}）")
    check(L.detection_size(16000, 2) == (640, 5120000) and L.detection_size(360, 320) == (640, 720)
          and L.detection_size(10, 700) == (700, 10), "detection_size は detection_image の大きさ（幅 640 未満だけ拡大）")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(1 if selftest() else 0)
