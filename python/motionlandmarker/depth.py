"""深度推定（Apple Depth Pro 2）による複数人モードの補助．任意（uv sync --extra depth）で，既定はオフ．

Depth Pro 2（https://github.com/apple-aiml-research/ml-depth-pro-2）は 1 枚の画像から画素ごとの距離
（カメラの光軸方向の奥行き，メートル）とカメラの焦点距離を推定する．学習済みの重みは
Apple Machine Learning Research Model License で「非営利の研究目的に限る」（初回に自動でダウンロードされる）．
"Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement."

使うかどうかの切り替え（ライセンスの都合で，使えない場面では確実に止められるように）:
- 入れない：uv sync で --extra depth を付けなければ depth_pro_2 も重みも入らない
- 入れても既定はオフ：GUI の「深度（研究用）」か，動画の処理の --depth を指定したときだけ使う
- 環境全体で禁止：環境変数 ML_DEPTH=off（0 / false / no も可）を設定すると，入っていても使えない
  （GUI のチェックは押せず，--depth はエラー．Pipeline.set_depth も受け付けない）

使い方:
- 人物ごとの切り出し（mask_crop）：Holistic に渡す切り出しのうち，他の人の枠の中にある，その人より明らかに奥の画素
  （後ろの人）と，手前で重なっている別の人の画素を塗りつぶす．その人より手前というだけの画素は消さない（前に伸ばした腕は
  0.5〜0.8 m 手前に来るため）．深度の輪郭はぼやけるので，塗る範囲は少し縮めて人の輪郭のまわりを残す．
  人どうしが重なったときに別の人の手や顔を拾うのを減らす．
- 体の向きと大きさ（torso_geometry）：両肩とその下の胸の範囲の画素を 3 次元に戻して平面を当てはめ，
  両肩の画素を通る視線と平面の交点を肩の 3 次元位置とする（肩の画素の深度は体の輪郭で背景を拾いやすいため直接は使わない）．
  そこから体の向き（ヨー），肩幅（m），カメラからの距離（m）を出す．

カメラは主点が画像の中心のピンホールとみなす（Depth Pro 2 も画角から焦点距離を出しており，主点は扱わない）．
座標は x 右・y 下・z 奥（光軸方向）．MediaPipe のワールド座標と同じ向きなので，ヨーの符号も揃う．

カメラ映像では推定が 1 枚 160〜250 ms 程度（M5，S モデル，640×360）かかるので，DepthEstimator が別のスレッドで
最新のフレームだけを INTERVAL_MS ごとに推定し，MAX_AGE_MS より古い結果は使わない（人が動くと位置がずれるため）．
PyTorch の MPS（Apple の GPU）は複数のスレッドから同時に使えない（Metal のエラーで落ちる）ので，深度推定を一度でも
使ったあとの MPS では，YOLO と深度推定が gpu_lock で順番に GPU を使う（使わない人の YOLO には何もしない）．
重みのダウンロードと読み込みは CPU で行い，GPU への転送だけをロックの中で行う（その間カメラ映像が止まらないように）．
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
CROP_MARGIN = 0.25          # 切り出しの余白（detectors.MultiDetector.CROP_MARGIN と同じ）
MAX_AGE_MS = 1000           # これより古い深度マップは使わない（カメラ映像．間隔＋推定時間より長く）
MAX_DEPTH_M = 50.0          # これより遠い（空など無限遠を含む）画素は無効とする

# 切り出しの塗りつぶし（mask_crop）
FAR_MARGIN_M = 0.5          # その人の深度よりこれ以上奥（かつ距離の 15% 以上奥）は背景とみなす
FAR_MARGIN_RATIO = 0.15
OCCLUDER_BAND_M = 0.35      # 別の人の深度 ±これ以内の画素はその人の体とみなす
OCCLUDER_AHEAD_M = 0.3      # 別の人がこれ以上手前にいるときだけ，その人の体を塗りつぶす
EDGE_KEEP = 0.03            # 塗りつぶす範囲を出力画像の幅のこの割合だけ縮める（深度の輪郭はぼやけるので，
                            # 指先や手の縁を背景と見なして消さないよう，人の輪郭のまわりを残す）

# 胸の平面（torso_geometry）
CHEST_DROP = 0.6            # 胸の範囲：両肩から肩幅（画像上）の 0.6 倍だけ下まで
CHEST_SHRINK = 0.15         # 胸の範囲を中心へ縮める割合（輪郭の画素を避ける）
MIN_PLANE_PIXELS = 60
MAX_PLANE_RESIDUAL_M = 0.05
SHOULDER_RANGE_M = (0.2, 0.7)   # 肩幅がこの範囲外なら平面の当てはめが外れたとみなす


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
        self._thread = threading.Thread(target=self._run, name="depth", daemon=True)
        self._thread.start()

    def submit(self, bgr: np.ndarray, timestamp_ms: int):
        with self._cond:
            self._pending = (bgr, timestamp_ms)
            self._cond.notify()

    def latest(self, now_ms: int) -> DepthMap | None:
        """now_ms から見て MAX_AGE_MS 以内の深度マップ．無ければ None."""
        with self._lock:
            d = self._latest
        if d is None or now_ms - d.timestamp_ms > MAX_AGE_MS or now_ms < d.timestamp_ms - MAX_AGE_MS:
            return None
        return d

    def close(self):
        with self._cond:
            self._stop = True
            self._cond.notify()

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
            t = time.monotonic()
            try:
                d = model.estimate(bgr, ts)
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
                print("深度推定に失敗しました:", self.error, file=sys.stderr, flush=True)
                continue
            self.last_ms = (time.monotonic() - t) * 1000
            with self._lock:
                self._latest = d
            # GPU を YOLO と分け合うため，次の推定まで間を空ける（その間に来たフレームは最新のものだけ残る）
            time.sleep(max(0.0, INTERVAL_MS / 1000 - self.last_ms / 1000))


def disabled_by_env() -> bool:
    """環境変数 ML_DEPTH で深度推定を禁止しているか."""
    import os
    return os.environ.get("ML_DEPTH", "").strip().lower() in ("off", "0", "false", "no")


def unavailable_reason() -> str | None:
    """深度推定を使えない理由（使えるなら None）．depth_pro_2 は読み込まずに調べる."""
    import importlib.util
    if disabled_by_env():
        return "環境変数 ML_DEPTH=off で無効にされています"
    if importlib.util.find_spec("depth_pro_2") is None:
        return "depth_pro_2 が入っていません（uv sync --extra multi --extra depth）"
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


def torso_geometry(dm: DepthMap, pose: np.ndarray) -> Torso | None:
    """pose（画像の正規化座標 (33, 4)）から胸の範囲を決めて平面を当てはめる．取れなければ None."""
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
    z = dm.depth[vs, us]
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
