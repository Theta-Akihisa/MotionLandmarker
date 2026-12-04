"""MediaPipe landmark sidecar（1人 / 複数人）.

Protocol (binary stdin / text stdout):
  stdin  : [uint32 BE payload_len][uint64 BE timestamp_ms][画像（JPEG．動画ファイルのフレームと深度推定を使うときは BMP．cv2.imdecode で読む）]
           画像の幅は INFERENCE_WIDTH（640）か，それより小さい動画では元の大きさ．幅が INFERENCE_WIDTH 未満の画像は
           cv2.resize（INTER_AREA）で幅 INFERENCE_WIDTH に拡大して検出に使い，深度推定は受け取った大きさのまま行う
           （Python 版 pipeline.py / depth.py と同じ）．幅 INFERENCE_WIDTH 以上の画像はそのまま使う（以前の版のアプリは
           常に幅 640 で送るので動作は変わらない）
           payload_len == 0 は制御メッセージ．timestamp_ms の値で次のどちらか（どちらも必ず 1 行の応答を返す）:
             1 / 2      : モード番号（1: 1人，2: 複数人）．応答は {"mode": 1|2}
             16〜31     : 深度推定の設定（DEPTH_CONTROL = 16 にビットを足す．bit0: 使う，bit1: 毎フレーム同期して推定する
                          （動画の処理），bit2: 1 人モードで本人より奥の画素を塗りつぶす，bit3: 1 人モードの深度の画像
                          （depth_preview）を返す）．bit3 の無い 16〜23 は以前の版と同じ意味．
                          応答は {"depth": {"on": bool, "state": ..., "error": str | null, ...}}（depth_status 参照）．
                          使えない（ML_DEPTH=off，depth_pro_2 が無い，重みの読み込みに失敗）ときは "on": false と理由を返す．
                          同期して推定する設定では，重みの読み込み（初回はダウンロード）が終わってから応答する
             3          : 検出器の作り直し（動画の処理の前後．今のモードの検出器を作り直し，追跡・人物番号・覚えている距離と
                          肩幅を捨てる．Python 版 pipeline.reset_tracking と同じ）．応答は {"mode": 今のモード}
                          （作り直せなければ元の検出器のまま {"mode": n, "error": 理由}）
             4          : カメラの切り替え（ライブの深度推定が覚えている焦点距離と前のカメラの深度マップを捨て，次の推定で
                          焦点距離を推定し直す．Depth Pro 2 の焦点距離は最初の推定を使い回すため．検出器が覚えている距離と肩幅も
                          捨てる）．応答は {"mode": 今のモード}
                          （4 を知らない古い版も同じ応答になる）
             それ以外の値は無視し，今のモードを {"mode": n} で返す（古い版と同じ．3 を知らない古い版もこの応答になる）
  stdout : one JSON object per line
           {"t": timestamp_ms,
            "pose": [[x,y,z,vis]*33] | [], "pose_world": [[x,y,z]*33] | [],
            "face": [[x,y,z]*478] | [], "lh": [[x,y,z]*21] | [], "rh": [[x,y,z]*21] | [],
            "people": [ {同じキー} , ... ]   # 複数人モードのみ．中央の人物を除く他の人物
           }
           pose / face / lh / rh は「画面中央に最も近い人物」（複数人モード）または検出した1人（1人モード）．
           複数人モードでは各人物（中央の人物は最上位）に次のキーも付く：
             "id"  : YOLO の追跡 ID（フレームをまたいで同じ人に同じ値．追跡できなかったときは null）
             "bbox": [x, y, w, h]  YOLO の人物の枠（切り出しの余白を含まない．元画像に対する正規化 0〜1）
           深度推定を使っているときだけ（全モード）:
             各人物（1 人モードは最上位）に "distance_m"（カメラから両肩の中点までの奥行き m）と "shoulder_m"（肩幅 m）．
               値が無ければキーを省く．深度マップが古いフレームでも GEOMETRY_HOLD_FRAMES の間は前回の値を出す
             最上位に "depth": 深度推定の状態（depth_status．{"on": true, "state": "loading" | "ready" | "error", ...}）
           深度の画像を求められているとき（bit3）だけ，1 人モードで新しい深度マップができたフレームに:
             "depth_preview": 色を付けた深度の画像（幅 320 px の JPEG の base64．近い = 赤・黄，遠い = 青，無効 = 暗い灰色．
                              depth_assist.preview_jpeg）
             "depth_range"  : [近 m, 遠 m]（色の範囲．有効な画素の深度の 2〜98 パーセンタイル．小数 2 桁）
             新しい深度マップが無いフレームには付けない（表示側は最後に受け取った画像を出し続ける）
  起動の直後に {"pid": このプロセスの PID}（アプリが止まったサイドカーを uv と一緒に確実に終了させるため．古いアプリは読み飛ばす），
  準備ができたら {"ready": true}，モード切り替え完了時に {"mode": 1|2} を出す．
  モードの検出器を作れなかったとき（yolo11n.pt を取得できないなど）は元のモードのまま {"mode": 元, "error": 理由} を返す．
  1 フレームの処理に失敗したときも必ず 1 行返す：{"t": ts, 空の人物（複数人モードは "people": [] も）, "error": 理由}．
  失敗が MAX_CONSECUTIVE_ERRORS フレーム続いたら終了する（終了コード 1）．
  検出に使う画像の幅か高さが MAX_DETECTION_SIDE 以上（幅 640 にすると極端に縦長になる画像）は MediaPipe が扱えない
  （OpenCV の remap の assertion でプロセスが落ちる）ので，検出も深度推定もせずに空の結果と "error" を返す
  （続けて失敗した数には数えない．そういう動画でも終了しない）．
  出力は必ず有限の数値だけの JSON にする（NaN・無限大を含むランドマークの部位は未検出 [] にする）．

1人モードは Holistic Landmarker．複数人モードは YOLO（yolo11n）で人物の枠を検出・追跡し，
人物ごとに切り出して Holistic Landmarker を適用する（出力形式は1人モードと同じ）．
"""
import base64
import json
import math
import os
import re
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

import depth_assist as D   # numpy と OpenCV だけを使う（depth_pro_2 と torch は深度推定を使うときに初めて読み込む）

MODEL_BASE = "https://storage.googleapis.com/mediapipe-models/"
MODELS = {
    "holistic_landmarker.task": MODEL_BASE + "holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task",
}
# YOLO の重み（yolo11n.pt）は ultralytics が同じ場所へ自動でダウンロードする
# 複数人モードで検出する最大人数（YOLO の信頼度の高い順に残し，出力は画面中央に近い順．Python 版と同じ）
MAX_PEOPLE = 5

MODE_SINGLE = 1
MODE_MULTI = 2
# 制御メッセージ：検出器の作り直し（応答は {"mode": 今のモード}）
RESET_CONTROL = 3
# カメラの切り替えの制御メッセージ（深度推定の焦点距離を推定し直す）
CAMERA_CHANGED_CONTROL = 4

# 検出（Holistic / YOLO）に渡す画像の幅（Python 版 pipeline.INFERENCE_WIDTH と同じ）．これより狭い画像は拡大する
INFERENCE_WIDTH = 640
# MediaPipe（内部の OpenCV の remap）が扱える画像の幅・高さの上限（SHRT_MAX = 32767 未満．32767 で落ちる）
MAX_DETECTION_SIDE = 32767

# 深度推定の制御メッセージ（16 + ビット．bit0: 使う，bit1: 同期，bit2: 1 人モードの塗りつぶし，bit3: 深度の画像）
DEPTH_CONTROL = 16
DEPTH_ON, DEPTH_SYNC, DEPTH_SINGLE_MASK, DEPTH_PREVIEW = 1, 2, 4, 8
DEPTH_BITS = 16             # 制御メッセージの値は DEPTH_CONTROL 〜 DEPTH_CONTROL + DEPTH_BITS - 1
# 深度マップが古いフレームでも，前回の距離と肩幅を使い続けるフレーム数（Python 版と同じ）
GEOMETRY_HOLD_FRAMES = 150
# 1 フレームの処理の失敗がこれだけ続いたら終了する（1 回の失敗では止めず，空の結果を返して続ける）
MAX_CONSECUTIVE_ERRORS = 30
# モデルのダウンロードのソケットの 1 回の読み書きの期限（秒）．止まった接続で準備ができないまま待ち続けないように
DOWNLOAD_TIMEOUT = 60
SUPPORT_MODELS = os.path.expanduser("~/Library/Application Support/MotionLandmarker/models")


def model_path(name: str) -> str:
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", name)
    if os.path.exists(here):
        return here
    os.makedirs(SUPPORT_MODELS, exist_ok=True)
    path = os.path.join(SUPPORT_MODELS, name)
    if not os.path.exists(path) and name in MODELS:
        download(MODELS[name], path)
    return path   # MODELS に無いもの（YOLO の重み）は呼び出し側がダウンロードする


def download(url: str, path: str) -> None:
    """url を path に保存する．同じディレクトリの一時ファイルに落としてから置き換えるので，途中で切れても
    壊れたファイルが path に残らない."""
    print(f"downloading {os.path.basename(path)}...", file=sys.stderr, flush=True)
    tmp = f"{path}.part{os.getpid()}"
    try:
        # 接続・読み込みが DOWNLOAD_TIMEOUT 秒止まったら失敗にする（urlretrieve には期限が無い）
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
            expected = r.headers.get("Content-Length")
            size = f.tell()
        # 途中で切れた（Content-Length より短い）ものは使わない（urlretrieve と同じ）
        if expected is not None and expected.isdigit() and size < int(expected):
            raise urllib.error.ContentTooShortError(
                f"ダウンロードが途中で切れました（{size} / {expected} バイト）", None)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def pid_alive(pid: int) -> bool:
    """pid のプロセスが動いているか."""
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def cleanup_models(folder: str) -> list[str]:
    """以前のサイドカーが途中で終了して残した一時ファイルを片付ける（起動時）．
    {名前}.part{pid}（ダウンロードの途中）は消す．{名前}.bad{pid}（読めなかったので脇に退けた重み）は，本体が無ければ戻し
    （取り直しの途中で終了した．使えていた重みを失わないように），あれば消す．pid のプロセスが動いていれば（別のサイドカーが
    使っている）触らない．したことを返す."""
    done = []
    try:
        names = os.listdir(folder)
    except OSError:
        return done
    for name in names:
        m = re.fullmatch(r"(.+)\.(part|bad)(\d+)", name)
        if m is None or pid_alive(int(m.group(3))):
            continue
        path = os.path.join(folder, name)
        base = os.path.join(folder, m.group(1))
        try:
            if m.group(2) == "bad" and not os.path.exists(base):
                os.replace(path, base)
                done.append(f"restored {m.group(1)}")
            else:
                os.remove(path)
                done.append(f"removed {name}")
        except OSError as e:
            print(f"{name} を片付けられません:", error_text(e), file=sys.stderr, flush=True)
    return done


def load_model(name: str, create):
    """create(重みのパス) でモデルを作る．アプリが取得した重み（Application Support）が読めなければ
    （以前の版で途中まで落とした壊れたファイルなど）消して取り直し，もう 1 度だけ試す."""
    path = model_path(name)
    try:
        return create(path)
    except Exception as e:
        if os.path.dirname(os.path.abspath(path)) != os.path.abspath(SUPPORT_MODELS) or not os.path.exists(path):
            raise
        print(f"{name} を読み込めないので取り直します: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        # 壊れていたのではない（取り直しても読めない・オフラインで取れない）ときに重みを失わないよう，脇に退けておき，
        # 取り直して読めなければ戻す
        aside = f"{path}.bad{os.getpid()}"
        os.replace(path, aside)
        try:
            model = create(model_path(name))
        except Exception:
            if os.path.exists(path):
                os.remove(path)
            os.replace(aside, path)
            raise
        os.remove(aside)
        return model


def landmark_list(lms, with_vis: bool, fx=lambda v: v, fy=lambda v: v, fz=lambda v: v):
    """ランドマーク → [[x, y, z(, vis)]...]．座標に NaN・無限大が 1 つでもあれば，その部位は未検出（[]）にする
    （JSON に書けず，呼び出し側は点の数で検出の有無を見るため）．visibility は無い・有限でなければ 0."""
    out = []
    for l in lms:
        x, y, z = fx(l.x), fy(l.y), fz(l.z)
        if x is None or y is None or z is None or not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            return []
        row = [float(x), float(y), float(z)]
        if with_vis:
            v = l.visibility
            row.append(float(v) if v is not None and math.isfinite(v) else 0.0)
        out.append(row)
    return out


def norm(lms, with_vis: bool):
    return landmark_list(lms, with_vis)


def empty_person():
    return {"pose": [], "pose_world": [], "face": [], "lh": [], "rh": []}


def finite(v):
    """JSON に書ける有限の float（4 桁に丸める）．NaN・無限大・None は None（JSON の NaN は Swift 側で読めない）."""
    if v is None:
        return None
    v = float(v)
    return round(v, 4) if math.isfinite(v) else None


def put_geometry(p: dict, distance, shoulder):
    """人物の辞書に distance_m / shoulder_m を書く（値が無いキーは書かない）."""
    for key, v in (("distance_m", finite(distance)), ("shoulder_m", finite(shoulder))):
        if v is not None:
            p[key] = v


def pose_array(pose) -> np.ndarray:
    """[[x, y, z, vis]*33] → (33, 4)．無ければ (0, 4)."""
    return np.asarray(pose, np.float64) if pose else np.zeros((0, 4))


def hand_points(person: dict) -> np.ndarray:
    pts = [np.asarray(person[k], np.float64)[:, :2] for k in ("lh", "rh") if person.get(k)]
    return np.concatenate(pts) if pts else np.zeros((0, 2))


class SingleDetector:
    """Holistic Landmarker（1人）．

    深度マップを渡されたら（depth_assist.py．Python 版 detectors.SingleDetector と同じ）:
    - 本人より奥の画素の塗りつぶし（depth_assist.mask_behind）は使わない．Python 版の録画での測定で効果が無く，遠くの
      複数人の映像で対象が別の人に変わったため，detect の中にコメントアウトして残している．mask_behind の引数（制御メッセージの
      bit2）は互換のために受け付けるだけで何もしない
    - 胸の平面からカメラからの距離と肩幅（m）を求める．深度マップが無いフレームでも GEOMETRY_HOLD_FRAMES の間は前回の値を使う
    """

    PREV_POSE_FRAMES = 5        # これより前に見つけた姿勢は塗りつぶしに使わない（見失った後に別の人を守らないように）

    def __init__(self):
        self.lm = create_holistic()
        self.frame_no = 0
        self.prev = None        # 直前の（姿勢 (33, 4)，手の点 (N, 2)，フレーム）
        self.geometry = None    # （距離 m，肩幅 m，求めたフレーム）

    def clear_geometry(self):
        self.geometry = None

    def detect(self, image, ts, depth=None, mask_behind=False):
        self.frame_no += 1
        # 本人より奥の画素の塗りつぶし（使わない．理由はクラスの説明．試すときはコメントを外す）
        # if (depth is not None and mask_behind and self.prev is not None
        #         and self.frame_no - self.prev[2] <= self.PREV_POSE_FRAMES):
        #     rgb = image.numpy_view()
        #     mask = D.mask_behind(depth, self.prev[0], self.prev[1], (rgb.shape[1], rgb.shape[0]))
        #     if mask is not None and mask.any():
        #         rgb = rgb.copy()
        #         rgb[mask] = 0
        #         image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        r = self.lm.detect_for_video(image, ts)
        p = {
            "pose": norm(r.pose_landmarks, True),
            "pose_world": norm(r.pose_world_landmarks, False),
            "face": norm(r.face_landmarks, False),
            "lh": norm(r.left_hand_landmarks, False),
            "rh": norm(r.right_hand_landmarks, False),
        }
        if len(p["pose"]) != 33:
            return p, []
        pose = pose_array(p["pose"])
        self.prev = (pose, hand_points(p), self.frame_no)
        held = (self.geometry if self.geometry is not None and self.frame_no - self.geometry[2] <= GEOMETRY_HOLD_FRAMES
                else (None, None, 0))
        if depth is not None:
            tg = D.torso_geometry(depth, pose)
            # 胸の平面が当てはまらなければ，距離は胸の深度の中央値，肩幅は前回の値
            dist = tg.distance_m if tg is not None else D.chest_depth(depth, pose)
            if dist is not None:
                self.geometry = (dist, tg.shoulder_m if tg is not None else held[1], self.frame_no)
                held = self.geometry
        put_geometry(p, held[0], held[1])
        return p, []

    def close(self):
        self.lm.close()


class MultiDetector:
    """YOLO で人物の枠を検出し，人物ごとに切り出して Holistic Landmarker を適用する（複数人）。

    ランドマークの精度と出力形式は 1 人モードと同じ（33 点 + ワールド座標 + 顔 478 点 + 手 21 点）。
    Holistic は VIDEO モードで前フレームの状態を使うため，YOLO の追跡 ID ごとに別のインスタンスを持つ。
    """

    # 切り出し枠の余白（枠の幅・高さに対する比）
    CROP_MARGIN = 0.25
    # YOLO の信頼度がこれ未満の枠は無視
    MIN_CONF = 0.4
    # 枠の高さが画面の高さに対してこれ未満の人は「後ろにいる」とみなして除く
    MIN_BOX_HEIGHT = 0.25
    # 使わなくなった追跡 ID の Holistic を捨てるまでのフレーム数
    STALE_FRAMES = 30
    # Holistic（VIDEO モード）は入力サイズが変わると落ちるため，切り出しはこの正方形に
    # 縦横比を保って収める（余白は黒）
    CANVAS = 512

    def __init__(self):
        from ultralytics import YOLO
        import torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.yolo = load_model("yolo11n.pt", YOLO)
        self.holistics = {}   # track_id -> (HolisticLandmarker, last_seen_frame)
        # 深度推定で求めた追跡 ID ごとの（距離 m，肩幅 m，求めたフレーム）．深度マップが古いフレームでも
        # GEOMETRY_HOLD_FRAMES の間は使い続ける（距離はゆっくりしか変わらず，表示が点滅しないように）
        self.geometry = {}
        self.frame_no = 0

    def clear_geometry(self):
        self.geometry.clear()

    def _holistic(self, track_id):
        entry = self.holistics.get(track_id)
        if entry is None:
            entry = [create_holistic(), self.frame_no]
            self.holistics[track_id] = entry
        entry[1] = self.frame_no
        return entry[0]

    def _drop_stale(self):
        for tid in [t for t, (_, seen) in self.holistics.items() if self.frame_no - seen > self.STALE_FRAMES]:
            self.holistics.pop(tid)[0].close()
        for tid in [t for t, (_, _, f) in self.geometry.items() if self.frame_no - f > GEOMETRY_HOLD_FRAMES]:
            del self.geometry[tid]

    def detect(self, image, ts, depth=None, mask_behind=False):
        """depth（深度マップ）があれば，切り出しのうち他の人の枠の中の奥の画素と手前で重なる別の人を塗りつぶしてから
        Holistic に渡し，人物ごとにカメラからの距離と肩幅（m）を求める（Python 版 detectors.MultiDetector と同じ）.
        mask_behind は 1 人モード用で，ここでは使わない."""
        self.frame_no += 1
        rgb = image.numpy_view()
        h, w = rgb.shape[:2]
        # YOLO の追跡（person クラスのみ）。BGR 入力を想定しているので変換する．
        # MPS は深度推定のスレッドと同時に使えないので，GPU から結果を取り出すまでロックの中で行う
        with D.gpu_lock(self.device):
            # 検出数は信頼度の高い順に最大 MAX_PEOPLE 人まで（Python 版 detectors.MultiDetector と同じ）．Holistic をかける
            # （人物ごとに作る）のもこの人数までにする（人が多い映像で最初のフレームが重くなりすぎないように）
            res = self.yolo.track(rgb[:, :, ::-1], persist=True, classes=[0], conf=self.MIN_CONF,
                                  device=self.device, verbose=False, imgsz=640, max_det=MAX_PEOPLE)[0]
            has_boxes = res.boxes is not None and len(res.boxes) > 0
            boxes = res.boxes.xyxy.cpu().numpy() if has_boxes else None
            # 追跡 ID が付かなかったフレームは None（番号でごまかすと別人の ID と衝突するため）
            ids = ((res.boxes.id.cpu().numpy().astype(int).tolist() if res.boxes.id is not None
                    else [None] * len(boxes)) if has_boxes else None)
            confs = res.boxes.conf.cpu().numpy() if has_boxes else None
        people = []
        if has_boxes:
            cands = []
            for i, ((x1, y1, x2, y2), tid, conf) in enumerate(zip(boxes, ids, confs)):
                bh = (y2 - y1) / h
                if bh < self.MIN_BOX_HEIGHT:
                    continue
                nb = (float(x1 / w), float(y1 / h), float((x2 - x1) / w), float((y2 - y1) / h))
                cands.append((i, x1, y1, x2, y2, tid, nb, depth.person_depth(nb) if depth is not None else None))
            for i, x1, y1, x2, y2, tid, nb, pd in cands:
                # 余白付きで切り出す
                mw, mh = (x2 - x1) * self.CROP_MARGIN, (y2 - y1) * self.CROP_MARGIN
                cx1, cy1 = int(max(0, x1 - mw)), int(max(0, y1 - mh))
                cx2, cy2 = int(min(w, x2 + mw)), int(min(h, y2 + mh))
                if cx2 - cx1 < 32 or cy2 - cy1 < 32:
                    continue
                crop = rgb[cy1:cy2, cx1:cx2]
                ch, cw = crop.shape[:2]
                scale = self.CANVAS / max(cw, ch)
                rw, rh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
                canvas = np.zeros((self.CANVAS, self.CANVAS, 3), dtype=np.uint8)
                canvas[:rh, :rw] = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_AREA)
                if pd is not None:
                    others = [(o[6], o[7]) for o in cands if o[0] != i and o[7] is not None]
                    mask = D.mask_crop(depth, (cx1, cy1, cx2, cy2), (w, h), (nb, pd), others, (rw, rh))
                    canvas[:rh, :rw][mask] = 0
                # 追跡 ID が無い人は枠の順番をキーにする（同じフレーム内で 1 つの Holistic に
                # 同じ時刻を 2 回渡すと VIDEO モードが落ちるため，人ごとに別のキーにする）
                r = self._holistic(tid if tid is not None else f"untracked_{i}").detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=canvas), ts)
                if not r.pose_landmarks:
                    continue
                # キャンバスの正規化座標 → 元画像の正規化座標
                #   キャンバス px = l.x * CANVAS，切り出し px = / scale，元画像 px = + cx1，正規化 = / w
                kx = self.CANVAS / scale / w
                ky = self.CANVAS / scale / h
                ox, oy = cx1 / w, cy1 / h

                def to_full(lms, with_vis):
                    # z は x と同じ尺度（キャンバス幅基準）なので同じ比で直す
                    return landmark_list(lms, with_vis, lambda x: ox + x * kx, lambda y: oy + y * ky, lambda z: z * kx)

                p = empty_person()
                p["pose"] = to_full(r.pose_landmarks, True)
                if len(p["pose"]) != 33:
                    continue        # 座標が有限でない姿勢は未検出として扱う
                p["pose_world"] = norm(r.pose_world_landmarks, False)
                p["face"] = to_full(r.face_landmarks, False)
                p["lh"] = to_full(r.left_hand_landmarks, False)
                p["rh"] = to_full(r.right_hand_landmarks, False)
                p["id"] = tid
                p["bbox"] = [float(max(0.0, x1 / w)), float(max(0.0, y1 / h)),
                             float(min(1.0, x2 / w) - max(0.0, x1 / w)),
                             float(min(1.0, y2 / h) - max(0.0, y1 / h))]
                p["_cx"] = (x1 + x2) / 2 / w
                if depth is not None:
                    tg = D.torso_geometry(depth, pose_array(p["pose"]))
                    dist, shoulder = (tg.distance_m, tg.shoulder_m) if tg is not None else (pd, None)
                    if tid is not None:
                        self.geometry[tid] = (dist, shoulder, self.frame_no)
                    put_geometry(p, dist, shoulder)
                elif tid is not None and (g := self.geometry.get(tid)) is not None \
                        and self.frame_no - g[2] <= GEOMETRY_HOLD_FRAMES:
                    put_geometry(p, g[0], g[1])
                people.append(p)
        self._drop_stale()

        if not people:
            return empty_person(), []
        # 中央の人物：枠の中心 x が 0.5 に最も近い人
        people.sort(key=lambda p: abs(p["_cx"] - 0.5))
        for p in people:
            p.pop("_cx", None)
        if len(people) > MAX_PEOPLE:
            people = people[:MAX_PEOPLE]
        return people[0], people[1:]

    def close(self):
        """閉じる（モードの切り替え・検出器の作り直しで差し替えるとき）．MPS は深度推定のスレッドと同時に使えないので，
        YOLO のモデルを手放すのも GPU のロックの中で行う（閉じた後は使わない）."""
        with D.gpu_lock(self.device):
            for lm, _ in self.holistics.values():
                lm.close()
            self.holistics.clear()
            self.yolo = None


class DepthRunner:
    """深度推定の状態（制御メッセージで切り替える．Python 版 pipeline.Pipeline._depth_for と同じ間引き方）.

    カメラ映像（sync = False）は DepthEstimator が別のスレッドで最新のフレームだけを推定する．
    複数人モードは人どうしの切り出しが重なっているときだけ INTERVAL_MS ごと（それ以外は IDLE_INTERVAL_MS ごと），
    1 人モードは SINGLE_INTERVAL_MS ごと．動画の処理（sync = True）は毎フレームその場で推定する．
    検出器を作り直しても（モードの切り替え，入力サイズの変化）推定器はそのまま使う．
    """

    def __init__(self):
        self.on = False
        self.sync = False
        self.single_mask = False
        self.preview = False        # 1 人モードの深度の画像を返すか
        self.previewed = None       # 最後に深度の画像を作った深度マップ（同じ深度マップから作り直さない）
        self.error = None           # 使えない理由（オンにできなかったとき）
        self.estimator = None       # D.DepthEstimator（カメラ映像）
        self.closed_estimators = []  # 止めた推定器（推定中なら終わってから止まる．終了時に待つ）
        self.model = None           # D.DepthModel（動画の処理）
        self.sync_ms = 0.0
        self.needed = True          # 人どうしの切り出しが重なっているか（複数人モードの推定の間隔）
        self.last_submit = -10**9

    def configure(self, on: bool, sync: bool, single_mask: bool, preview: bool = False) -> dict:
        """制御メッセージ．応答（{"depth": 状態}）を返す．同期の設定では重みの読み込みを待つ."""
        self.error = None
        if on:
            self.error = D.unavailable_reason()
            on = self.error is None
        self.on, self.sync, self.single_mask = on, sync and on, single_mask and on
        self.preview = preview and on
        self.previewed = None       # 設定を変えたら，次の深度マップから（今の深度マップでも）作り直す
        if not on:
            if self.estimator is not None:
                # ここでは待たない（応答を遅らせない）．終わるのを待つのは close() で（Python 版 pipeline と同じ）
                self.estimator.close()
                self.closed_estimators = [e for e in self.closed_estimators if e.alive()] + [self.estimator]
                self.estimator = None
            self.model = None
            return {"depth": self.status()}
        # このスレッド（YOLO と同じ）で GPU のロックを有効にしてから深度推定を始める
        D.enable_gpu_lock()
        if self.sync:
            if self.model is None:
                try:
                    self.model = D.DepthModel()
                except Exception as e:      # 依存関係や重みのダウンロードの失敗．深度なしで続ける
                    self.error = f"{type(e).__name__}: {e}"
                    print("深度推定を使えません:", self.error, file=sys.stderr, flush=True)
                    self.on = self.sync = self.single_mask = self.preview = False
        else:
            self.model = None       # 動画の処理が終わったら同期用のモデルを捨てる（GPU のメモリを空ける）
            if self.estimator is None:
                self.estimator = D.DepthEstimator()
                self.last_submit = -10**9
        return {"depth": self.status()}

    def camera_changed(self):
        """カメラの切り替え：覚えている焦点距離と前のカメラの深度マップを捨てる（次の推定で焦点距離を推定し直す）."""
        if self.estimator is not None:
            self.estimator.forget_camera()
            self.last_submit = -10**9     # 新しいカメラのフレームをすぐ推定する
        if self.model is not None:
            self.model.reset_focal()
        self.previewed = None

    def status(self) -> dict:
        """状態（JSON）．on: 使っているか，state: loading（重みの読み込み中）/ ready / error，ms: 直近の推定時間."""
        if not self.on:
            return {"on": False, "error": self.error}
        if self.sync:
            return {"on": True, "sync": True, "state": "ready" if self.model is not None else "loading",
                    "ms": finite(self.sync_ms), "device": self.model.device if self.model is not None else "",
                    "error": None}
        e = self.estimator
        if e is not None and e.error and not e.last_ms:
            return {"on": True, "sync": False, "state": "error", "error": e.error, "ms": None, "device": e.device}
        ready = e is not None and e.last_ms > 0
        return {"on": True, "sync": False, "state": "ready" if ready else "loading",
                "ms": finite(e.last_ms) if ready else None, "device": e.device if e is not None else "", "error": None}

    def depth_for(self, bgr, ts: int, multi: bool):
        """このフレームに使う深度マップ（無ければ None）."""
        if not self.on:
            return None
        if self.sync:
            if self.model is None:
                return None
            t = time.monotonic()
            try:
                d = self.model.estimate(bgr, ts)
            except Exception as e:
                print("深度推定に失敗しました:", f"{type(e).__name__}: {e}", file=sys.stderr, flush=True)
                return None
            self.sync_ms = (time.monotonic() - t) * 1000
            return d
        e = self.estimator
        if e is None or (e.error and not e.last_ms):
            return None
        if multi:
            e.interval_ms = D.INTERVAL_MS
            interval = D.INTERVAL_MS if self.needed else D.IDLE_INTERVAL_MS
        else:
            interval = e.interval_ms = D.SINGLE_INTERVAL_MS
        if ts - self.last_submit >= interval or ts < self.last_submit:
            e.submit(bgr, ts)
            self.last_submit = ts
        return e.latest(ts)

    def preview_for(self, dm) -> dict:
        """深度の画像を求められていて，dm が前回作ったのと別の（新しい）深度マップなら，結果に足すキー
        （depth_preview / depth_range）．それ以外は空."""
        if not self.preview or dm is None or dm is self.previewed:
            return {}
        self.previewed = dm
        p = D.preview_jpeg(dm)
        if p is None:
            return {}
        jpeg, rng = p
        return {"depth_preview": base64.b64encode(jpeg).decode("ascii"), "depth_range": rng}

    def close(self, timeout: float = 10.0):
        """終了時：推定のスレッドを止め，終わるのを最長 timeout 秒待つ（推定中ならそれが終わってから止まる）."""
        if self.estimator is not None:
            self.estimator.close()
            self.closed_estimators.append(self.estimator)
            self.estimator = None
        deadline = time.monotonic() + timeout
        for e in self.closed_estimators:
            if not e.close(max(0.0, deadline - time.monotonic())):
                print("深度推定のスレッドが終わらないまま閉じます", file=sys.stderr, flush=True)
        self.closed_estimators = []


def detection_image(bgr: np.ndarray) -> np.ndarray:
    """検出に使う画像（BGR）．幅が INFERENCE_WIDTH 未満なら Python 版（pipeline.process）と同じく
    cv2.resize（INTER_AREA）で幅 INFERENCE_WIDTH に拡大する（高さは縦横比から．Swift 版は幅 640 未満の動画を元の大きさで送る）."""
    h, w = bgr.shape[:2]
    if w >= INFERENCE_WIDTH:
        return bgr
    return cv2.resize(bgr, detection_size(h, w), interpolation=cv2.INTER_AREA)


def detection_size(h: int, w: int) -> tuple[int, int]:
    """detection_image が返す画像の（幅, 高さ）．拡大する前に大きさを確かめるため（極端に縦長の画像を拡大しない）."""
    if w >= INFERENCE_WIDTH:
        return w, h
    return INFERENCE_WIDTH, max(1, int(round(h * INFERENCE_WIDTH / w)))


def create_holistic():
    return load_model("holistic_landmarker.task", lambda path: vision.HolisticLandmarker.create_from_options(
        vision.HolisticLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=path),
            running_mode=vision.RunningMode.VIDEO,
        )))


def create_detector(mode):
    return MultiDetector() if mode == MODE_MULTI else SingleDetector()


def dumps(obj) -> str:
    """1 行の JSON（NaN・無限大は書かない．あれば ValueError）."""
    return json.dumps(obj, separators=(",", ":"), allow_nan=False)


def error_text(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}"


def main() -> int:
    # プロトコル用の標準出力を確保し，ライブラリ（ultralytics など）の print は標準エラーへ逃がす
    out = sys.stdout
    sys.stdout = sys.stderr
    for note in cleanup_models(SUPPORT_MODELS):
        print("models:", note, file=sys.stderr, flush=True)
    os.environ.setdefault("YOLO_VERBOSE", "False")
    depth = DepthRunner()
    try:
        # アプリが止まったサイドカー（uv run の子）を確実に終了させられるよう，最初に PID を知らせる
        out.write(dumps({"pid": os.getpid()}) + "\n")
        out.flush()
        return serve(sys.stdin.buffer, out, depth)
    except BrokenPipeError:
        return 0    # アプリが先に終わった（標準出力の読み手がいない）
    finally:
        depth.close()


def serve(stdin, out, depth) -> int:
    """プロトコルの処理（標準入力が閉じるまで）．続けて失敗して止めたときは 1 を返す."""
    mode = MODE_SINGLE
    detector = create_detector(mode)

    def reply(obj: dict):
        try:
            line = dumps(obj)
        except ValueError as e:       # NaN・無限大（ここには来ないはず）．応答の種類は保って読める形で返す
            print("応答を JSON にできません:", error_text(e), file=sys.stderr, flush=True)
            kind = next(iter(obj))
            line = dumps({kind: obj[kind] if kind == "mode" else {"on": False}, "error": error_text(e)})
        out.write(line + "\n")
        out.flush()

    reply({"ready": True})

    last_ts = -1
    errors = 0      # 続けて失敗したフレーム数
    # VIDEO モードは前フレームの状態を持ち越すため，入力画像のサイズが変わると落ちる．
    # サイズが変わったら検出器を作り直す．
    last_shape = None
    while True:
        header = stdin.read(12)
        if len(header) < 12:
            break
        length, ts = struct.unpack(">IQ", header)

        if length == 0:
            if DEPTH_CONTROL <= int(ts) < DEPTH_CONTROL + DEPTH_BITS:
                # 制御メッセージ：深度推定の設定
                bits = int(ts) - DEPTH_CONTROL
                try:
                    r = depth.configure(bool(bits & DEPTH_ON), bool(bits & DEPTH_SYNC), bool(bits & DEPTH_SINGLE_MASK),
                                        bool(bits & DEPTH_PREVIEW))
                except Exception as e:      # 応答は必ず返す（深度なしで続ける）
                    print("深度推定の設定に失敗しました:", error_text(e), file=sys.stderr, flush=True)
                    try:
                        depth.configure(False, False, False)
                    except Exception:
                        pass
                    depth.error = error_text(e)
                    r = {"depth": depth.status()}
                if not depth.on:
                    detector.clear_geometry()   # 深度推定をやめたら，覚えている距離と肩幅を捨てる
                print(f"depth -> {r['depth']}", file=sys.stderr, flush=True)
                reply(r)
                continue
            if int(ts) == CAMERA_CHANGED_CONTROL:
                # 制御メッセージ：カメラの切り替え（深度推定の焦点距離を推定し直す）．検出器・モードは変えないが，
                # 前のカメラで覚えた距離と肩幅（1 人・追跡 ID ごと）は捨てる（新しいカメラで出し続けないように）
                depth.camera_changed()
                detector.clear_geometry()
                print("camera changed; depth focal length and held geometry reset", file=sys.stderr, flush=True)
                reply({"mode": mode})
                continue
            if int(ts) == RESET_CONTROL:
                # 制御メッセージ：検出器の作り直し（動画の処理の前後）．Holistic（VIDEO モード）の前フレームの状態，YOLO の追跡，
                # 覚えている距離と肩幅（geometry）を持ち込まない．作れてから古い方を閉じる（作れなければ古い方のまま）
                error = None
                try:
                    new_detector = create_detector(mode)
                except Exception as e:
                    error = error_text(e)
                    print("検出器を作り直せません（元の検出器のまま）:", error, file=sys.stderr, flush=True)
                else:
                    detector.close()
                    detector = new_detector
                    last_shape = None
                    print("detector reset", file=sys.stderr, flush=True)
                reply({"mode": mode} if error is None else {"mode": mode, "error": error})
                continue
            # 制御メッセージ：モード切り替え．新しい検出器を作れてから古い方を閉じる（作れなければ元のモードのまま）
            new_mode = int(ts)
            error = None
            if new_mode in (MODE_SINGLE, MODE_MULTI) and new_mode != mode:
                print(f"switching mode {mode} -> {new_mode}", file=sys.stderr, flush=True)
                try:
                    new_detector = create_detector(new_mode)
                except Exception as e:
                    error = error_text(e)
                    print(f"モード {new_mode} の検出器を作れません（モード {mode} のまま）:", error,
                          file=sys.stderr, flush=True)
                else:
                    detector.close()
                    detector = new_detector
                    mode = new_mode
                    last_shape = None
                    depth.previewed = None      # 1 人モードに戻ったら，今の深度マップからも深度の画像を作る
            reply({"mode": mode} if error is None else {"mode": mode, "error": error})
            continue

        payload = stdin.read(length)
        if len(payload) < length:
            break
        ts = max(int(ts), last_ts + 1)  # VIDEO mode requires monotonic timestamps
        last_ts = ts
        try:
            bgr = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                # 復号できないフレームでも必ず 1 行返す（呼び出し側が結果を待っているため）
                line = dumps({"t": ts, **empty_person()})
            else:
                # 検出は幅 INFERENCE_WIDTH 以上の画像で，深度推定は受け取った画像（元の大きさ）で行う
                # 大きさは拡大する前に確かめる（極端に縦長の画像を幅 INFERENCE_WIDTH に拡大すると巨大になる）
                dw, dh = detection_size(*bgr.shape[:2])
                if max(dw, dh) >= MAX_DETECTION_SIDE:
                    # MediaPipe が扱えない大きさ（落ちる）．検出器は作り直さず，空の結果を返す（失敗の数には数えない）
                    reason = f"画像が大きすぎて検出できません（検出に使う画像 {dw}×{dh}）"
                    print(f"フレーム {ts}:", reason, file=sys.stderr, flush=True)
                    empty = {"t": ts, **empty_person(), "error": reason}
                    if mode == MODE_MULTI:
                        empty["people"] = []
                    out.write(dumps(empty) + "\n")
                    out.flush()
                    continue
                det = detection_image(bgr)
                rgb = cv2.cvtColor(det, cv2.COLOR_BGR2RGB)
                if last_shape is not None and rgb.shape[:2] != last_shape:
                    print(f"input size changed {last_shape} -> {rgb.shape[:2]}; recreating detector",
                          file=sys.stderr, flush=True)
                    new_detector = create_detector(mode)    # 作れてから古い方を閉じる（作れなければ古い方のまま）
                    detector.close()
                    detector = new_detector
                last_shape = rgb.shape[:2]
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                dm = depth.depth_for(bgr, ts, mode == MODE_MULTI)
                center, others = detector.detect(image, ts, dm, depth.single_mask)
                result = {"t": ts, **center}
                if mode == MODE_MULTI:
                    result["people"] = others
                    depth.needed = D.crops_overlap([p["bbox"] for p in ([center] if center.get("bbox") else []) + others])
                if depth.on:
                    result["depth"] = depth.status()
                    if mode == MODE_SINGLE:
                        result.update(depth.preview_for(dm))
                line = dumps(result)
            errors = 0
        except Exception as e:
            # 1 フレームの失敗では止めない．呼び出し側が結果を待っているので，必ず空の結果を 1 行返す
            errors += 1
            print(f"フレーム {ts} の処理に失敗しました（{errors} 回続けて）:", error_text(e), file=sys.stderr, flush=True)
            line = dumps({"t": ts, **empty_person(), "error": error_text(e)})
        out.write(line + "\n")
        out.flush()
        if errors >= MAX_CONSECUTIVE_ERRORS:
            print(f"{errors} フレーム続けて失敗したので終了します", file=sys.stderr, flush=True)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
