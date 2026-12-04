"""録画の再生時に波形を出すための指標の時系列（Swift 版 PlaybackTimeline.swift の移植）と，複数人の録画の人物ごとの Box."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .landmarks import Frame, Person, POSE_COUNT, FACE_COUNT, HAND_COUNT
from . import metrics as M

VARIANT_SUFFIXES = ("_overlay", "_raw", "_skeleton")


def recording_parts(video: Path) -> tuple[str, Path, str] | None:
    """動画 URL から (stem, 出力ルート, 種類) を取り出す．録画の配置（{root}/video_{種類}/{stem}_{種類}.mp4）で
    なければ None（名前の末尾が _overlay などでも，録画の配置でない動画はその動画そのものとして扱う）."""
    name = video.stem
    for suf in VARIANT_SUFFIXES:
        kind = suf[1:]
        if name.endswith(suf) and video.suffix == ".mp4" and video.parent.name == f"video_{kind}":
            return name[: -len(suf)], video.parent.parent, kind
    return None


def variant_path(root: Path, stem: str, variant: str) -> Path:
    return root / f"video_{variant}" / f"{stem}_{variant}.mp4"


class Timeline:
    def __init__(self, timestamps: np.ndarray, values: dict[str, np.ndarray]):
        self.timestamps = timestamps          # ms（int64）
        self.values = values                  # kind -> float32（NaN = 未検出）

    def __len__(self):
        return len(self.timestamps)

    @property
    def first_timestamp(self) -> int:
        return int(self.timestamps[0]) if len(self.timestamps) else 0

    @property
    def seconds(self) -> np.ndarray:
        """動画の先頭を 0 とした秒."""
        return (self.timestamps - self.first_timestamp) / 1000.0

    @classmethod
    def load_for_video(cls, video: Path) -> "Timeline | None":
        parts = recording_parts(video)
        if parts is None:
            return None
        stem, root, _ = parts
        csv_dir = root / "csv" / stem
        t = cls.load_metrics_csv(csv_dir / f"{stem}_metrics.csv")
        if t is not None:
            return t
        return cls.compute_from_landmark_csv(csv_dir, stem)

    @classmethod
    def load_metrics_csv(cls, path: Path) -> "Timeline | None":
        if not path.exists():
            return None
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header or header[:2] != ["frame", "timestamp_ms"]:
                return None
            kinds = header[2:]
            ts, cols = [], {k: [] for k in kinds}
            bad = None
            for row in reader:
                if not row:
                    continue        # 空行（csv.reader は [] を返す）は行として数えない（読めない最後の行の後ろの空行も）
                if bad is not None:
                    raise bad       # 読めない行が最後の行でなかった（途中が壊れている）
                if len(row) != len(header):
                    # 列数の合わない行も，最後の行（落ちた録画の書きかけ）だけは捨て，途中にあれば失敗にする
                    bad = ValueError(f"metrics CSV の列数が合いません（{len(row)} / {len(header)}）")
                    continue
                try:
                    t = int(row[1])
                    vals = [float(v) if v else np.nan for v in row[2:]]
                except ValueError as e:
                    # 落ちた録画の最後の行は数値の途中で切れていることがある．最後の行だけは読めなければ捨てる
                    # （途中の行を捨てると動画のフレームと行がずれるので，途中の行は従来どおり失敗にする）
                    bad = e
                    continue
                ts.append(t)
                for k, v in zip(kinds, vals):
                    cols[k].append(v)
        values = {k: np.array(cols.get(k, []), np.float32) if k in cols else np.full(len(ts), np.nan, np.float32)
                  for k in M.KINDS}
        return cls(np.array(ts, np.int64), values)

    @classmethod
    def compute_from_landmark_csv(cls, csv_dir: Path, stem: str) -> "Timeline | None":
        """metrics CSV が無い録画向け．ワールド座標は無いため体のヨーは出ない."""
        def rows(name):
            p = csv_dir / f"{stem}_{name}.csv"
            if not p.exists():
                return None
            with open(p, newline="", encoding="utf-8") as f:
                r = csv.reader(f); next(r, None)
                return list(r)
        pose, face, hand = rows("pose"), rows("face"), rows("hand")
        if pose is None or face is None or hand is None:
            return None
        n = min(len(pose), len(face), len(hand))

        def pts(cols, start, count, stride):
            out = np.zeros((count, stride), np.float64)
            for i in range(count):
                b = start + i * stride
                try:
                    out[i] = [float(cols[b + j]) for j in range(stride)]
                except (ValueError, IndexError):
                    return np.zeros((0, stride), np.float64)
            return out

        ts, vals = [], {k: [] for k in M.KINDS}
        prev = None
        for i in range(n):
            t = int(pose[i][1])
            p = Person(pose=pts(pose[i], 2, POSE_COUNT, 4), face=pts(face[i], 2, FACE_COUNT, 3),
                       left_hand=pts(hand[i], 2, HAND_COUNT, 3), right_hand=pts(hand[i], 2 + HAND_COUNT * 3, HAND_COUNT, 3))
            fr = Frame(timestamp_ms=t, person=p)
            m = M.compute(fr, prev)
            prev = fr
            ts.append(t)
            for k in M.KINDS:
                vals[k].append(m.get(k, np.nan))
        return cls(np.array(ts, np.int64), {k: np.array(v, np.float32) for k, v in vals.items()})


def _json_points(rows, cols: int) -> np.ndarray:
    if not rows:
        return np.zeros((0, cols), np.float64)
    keys = ("x", "y", "z", "visibility")[:cols]
    return np.array([[r.get(k, 0.0) for k in keys] for r in rows], np.float64)


def _finite_number(v) -> bool:
    """有限の数値か（float にできない大きな整数も有限として扱う．math.isfinite は OverflowError になるので使わない）."""
    return isinstance(v, int) or (isinstance(v, float) and math.isfinite(v))


def _opt_float(v) -> float | None:
    """数値なら float，それ以外（null，文字列，NaN・無限大，float にできない大きな整数）は None（値なし）."""
    if not _finite_number(v):
        return None
    try:
        return float(v)
    except OverflowError:
        return None


_TOKEN_MARGIN = 64      # バッファの終わりからこの文字数以内の失敗は，切れた語の途中かもしれない（それより長い語は無い）


def iter_json_array(path: Path, chunk_size: int = 1 << 20):
    """JSON の配列のファイルを 1 要素ずつ読む（全体を一度に Python のオブジェクトにしない）．
    書き方（インデントや改行）は問わない．配列でない・壊れているときは ValueError（json.JSONDecodeError）."""
    decoder = json.JSONDecoder()
    with open(path, encoding="utf-8") as f:
        buf, pos, eof = "", 0, False

        def fill() -> bool:
            nonlocal buf, pos, eof
            if eof:
                return False
            chunk = f.read(chunk_size)
            if not chunk:
                eof = True
                return False
            buf = buf[pos:] + chunk
            pos = 0
            return True

        def skip_ws():
            nonlocal pos
            while True:
                while pos < len(buf) and buf[pos] in " \t\r\n":
                    pos += 1
                if pos < len(buf) or not fill():
                    return

        skip_ws()
        if pos >= len(buf) or buf[pos] != "[":
            raise json.JSONDecodeError("JSON の配列ではありません", buf, pos)
        pos += 1
        first = True
        while True:
            skip_ws()
            if pos >= len(buf):
                raise json.JSONDecodeError("配列が閉じていません", buf, pos)
            if buf[pos] == "]":
                return
            if not first:
                if buf[pos] != ",":
                    raise json.JSONDecodeError("',' がありません", buf, pos)
                pos += 1
                skip_ws()
            while True:
                try:
                    item, end = decoder.raw_decode(buf, pos)
                except json.JSONDecodeError as e:
                    # 失敗した位置の後ろに十分な文字があれば，バッファの切れ目ではなくファイルが壊れている．
                    # 読み足しても同じ位置で失敗するので打ち切る（途中が壊れた大きいファイルで最後まで読み足して
                    # やり直し続けない）．切れ目で失敗するのは，失敗の位置がバッファの終わりの近く（切れた数値・
                    # true などの語・\uXXXX）か，文字列が閉じていない（位置は文字列の先頭）ときだけ
                    truncated = len(buf) - e.pos <= _TOKEN_MARGIN or e.msg.startswith("Unterminated string")
                    if truncated and fill():    # 要素の途中でバッファが切れている．続きを読んでやり直す
                        continue
                    raise
                # 数値はバッファの端で切れていても読めてしまう（"1.5e-7" が "1." で切れると 1 と読める）ので，
                # 要素の後ろに区切り（, か ]）が見えるまで読み足してやり直す
                rest = end
                while rest < len(buf) and buf[rest] in " \t\r\n":
                    rest += 1
                # 区切りがまだ読めていない（バッファの端）ときだけ読み足す．区切りの位置に別の文字がある
                # （ごみ・カンマ抜け）なら読み足しても直らないので，ファイルの終わりまで読み続けない
                if rest >= len(buf) - _TOKEN_MARGIN and (rest >= len(buf) or buf[rest] not in ",]") and fill():
                    continue
                if rest >= len(buf) or buf[rest] not in ",]":
                    # 要素の後ろに区切りが無いままファイルが終わっている（落ちた録画）．最後の要素は数値の途中で
                    # 切れているかもしれない（"-1e-300" が "-1e" で切れると -1 と読める）ので返さない
                    raise json.JSONDecodeError("配列が閉じていません", buf, rest)
                break
            pos = end
            first = False
            yield item


class PeopleTrack:
    """複数人モードの録画（{stem}_people.json）の人物ごとの Box と指標．

    frames[i] は動画の i フレーム目（== CSV の行）に写っている人物（Person．slot と bbox 付き）．
    slot_values は人物番号 -> 指標の時系列（kind -> float32，NaN = その人がいない / 未検出）．
    位置と向きの指標はライブと同じく正規化した座標から出す（normalize.py．動画の縦横比を使う）．
    ワールド座標（"world"）の無い古い録画では，人物ごとの体のヨーは出ず（ロールは画像座標から出す），
    正規化の体の向きの補正も画像の奥行きで代用する．
    """

    def __init__(self, timestamps: np.ndarray, frames: list[list[Person]], slot_values: dict[int, dict[str, np.ndarray]],
                 aspect: float = 16 / 9):
        self.timestamps = timestamps
        self.frames = frames
        self.slot_values = slot_values
        self.aspect = aspect          # 動画の幅 / 高さ（重ね合わせの正規化に使う）

    def __len__(self):
        return len(self.frames)

    def people_at(self, index: int) -> list[Person]:
        return self.frames[index] if 0 <= index < len(self.frames) else []

    @classmethod
    def load_for_video(cls, video: Path) -> "PeopleTrack | None":
        """people.json が無い，壊れている，または人物番号・Box の無い古い録画なら None（従来の表示にフォールバック）．
        大きいことがあるので，GUI では別スレッドで呼ぶ."""
        path = cls.path_for_video(video)
        if path is None or not path.exists():
            return None
        cap = cv2.VideoCapture(str(video))
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        cap.release()
        try:
            # 1 フレームずつ読んで必要な値だけ numpy にする（ファイル全体を Python の dict にすると何倍ものメモリを使う）
            return cls.from_rows(iter_json_array(path), w / h if w > 0 and h > 0 else 16 / 9)
        except (OSError, ValueError, TypeError, AttributeError, KeyError, OverflowError):
            return None     # 壊れている・形が違う（手で作ったファイルなど）なら従来の表示に戻す

    @staticmethod
    def path_for_video(video: Path) -> Path | None:
        parts = recording_parts(video)
        if parts is None:
            return None
        stem, root, _ = parts
        return root / "json" / stem / f"{stem}_people.json"

    @classmethod
    def from_rows(cls, rows, aspect: float = 16 / 9) -> "PeopleTrack | None":
        """rows は people.json の行（list でも 1 行ずつ返す iterable でもよい）."""
        ts, frames = [], []
        any_slot = False
        for row in rows:
            people = []
            for d in row.get("people") or []:
                slot, bbox = d.get("slot"), d.get("bbox")
                if (not isinstance(slot, (int, float)) or not math.isfinite(slot) or int(slot) <= 0 or not bbox
                        or len(bbox) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in bbox)):
                    continue
                slot = int(slot)
                any_slot = True
                people.append(Person(pose=_json_points(d.get("pose"), 4), pose_world=_json_points(d.get("world"), 3),
                                     face=_json_points(d.get("face"), 3),
                                     left_hand=_json_points(d.get("left"), 3), right_hand=_json_points(d.get("right"), 3),
                                     bbox=tuple(float(v) for v in bbox), slot=slot,
                                     distance_m=_opt_float(d.get("distance_m")), shoulder_m=_opt_float(d.get("shoulder_m"))))
            ts.append(int(row.get("timestamp_ms", 0)))
            frames.append(sorted(people, key=lambda p: p.slot))
        if not any_slot:
            return None
        slots = sorted({p.slot for fr in frames for p in fr})
        vals = {s: {k: np.full(len(frames), np.nan, np.float32) for k in M.KINDS} for s in slots}
        prev: dict[int, Frame] = {}
        for i, (t, people) in enumerate(zip(ts, frames)):
            cur = {}
            for p in people:
                fr = Frame(timestamp_ms=t, person=p)
                for k, v in M.compute(fr, prev.get(p.slot), aspect=aspect).items():
                    vals[p.slot][k][i] = v
                cur[p.slot] = fr
            prev = cur
        return cls(np.array(ts, np.int64), frames, vals, aspect)


class DepthTrack:
    """1 人モードで深度推定を使った録画（{stem}_depth.json）のフレームごとの距離と肩幅（m．値が無ければ None）."""

    def __init__(self, values: dict[int, tuple[float | None, float | None]]):
        self.values = values

    def at(self, index: int) -> tuple[float | None, float | None]:
        return self.values.get(index, (None, None))

    @classmethod
    def load_for_video(cls, video: Path) -> "DepthTrack | None":
        parts = recording_parts(video)
        if parts is None:
            return None
        stem, root, _ = parts
        path = root / "json" / stem / f"{stem}_depth.json"
        if not path.exists():
            return None
        try:
            with open(path, encoding="utf-8") as f:
                rows = json.load(f)
        except (OSError, ValueError):
            return None
        return cls.from_rows(rows)

    @classmethod
    def from_rows(cls, rows) -> "DepthTrack | None":
        if not isinstance(rows, list):
            return None
        values = {}
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            frame = row.get("frame", i)
            # frame が数値でない・NaN・無限大（手で書き換えたファイルなど）なら行の位置を使う（int() が例外にならないように）
            if not _finite_number(frame):
                frame = i
            # キーの省略と null はどちらも「値なし」
            values[int(frame)] = (
                _opt_float(row.get("distance_m")), _opt_float(row.get("shoulder_m")))
        return cls(values)


def depth_text(distance_m: float | None, shoulder_m: float | None) -> str | None:
    """映像のバッジに出す文字（例：「距離 2.3 m・肩幅 0.41 m」）．値が無ければ None."""
    parts = []
    if distance_m is not None:
        parts.append(f"距離 {distance_m:.1f} m")
    if shoulder_m is not None:
        parts.append(f"肩幅 {shoulder_m:.2f} m")
    return "・".join(parts) or None
