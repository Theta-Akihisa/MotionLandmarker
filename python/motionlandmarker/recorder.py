"""録画の書き出し（Swift 版 LandmarkRecorder.swift / video2landmark の save2csv.py, save2json.py と同じ形式）．

results_data/
  csv/{stem}/{stem}_{face,hand,pose,metrics}.csv
  json/{stem}/{stem}_{face,hand,pose}.json（複数人モードは {stem}_people.json も）
  video_raw / video_overlay / video_skeleton/{stem}_xxx.mp4

{stem}_people.json の各人物エントリは pose / face / left / right に加えて，
  "bbox": [x, y, w, h]（人物の枠．元画像に対する正規化 0〜1）
  "slot": 人物番号（1 始まり．フレームをまたいで同じ人は同じ番号）
  "world": pose のワールド座標（33 点の x, y, z．メートル．腰の中点が原点）．体の向きの補正（正規化）に使う
  "distance_m" / "shoulder_m": 深度推定を使ったときだけ．カメラから両肩の中点までの奥行きと肩幅（m）
を持つ（番号の無い古い録画には無い．world は v0.7 以降）．並びは従来どおり先頭が中央の人物．

1 人モードで深度推定を使ったときだけ json/{stem}/{stem}_depth.json を書く（Swift 版と同じ形式）:
  [{"frame": i, "timestamp_ms": t, "distance_m": 2.31, "shoulder_m": 0.41}, ...]
  録画の全フレームについて 1 行（frame は pose.json と同じ番号）．値が無いフレームはそのキーを省く
  （読むときは省略と null の両方を「値なし」とみなす）．複数人モードの距離と肩幅は people.json に書く．
"""
from __future__ import annotations

import contextlib
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from .landmarks import Frame, Person, POSE_COUNT, FACE_COUNT, HAND_COUNT
from .metrics import KINDS
from . import renderer


@contextlib.contextmanager
def _suppress_stderr():
    """コーデック探索中にネイティブ層が stderr へ書くエラーを抑える."""
    sys.stderr.flush()
    try:
        saved = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        yield
        return
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """H.264 (avc1) を試し，使えなければ mp4v にフォールバックする（Windows では通常 mp4v）."""
    for codec in ("avc1", "mp4v"):
        with _suppress_stderr():
            w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
            ok = w.isOpened()
        if ok:
            return w
        w.release()
    raise RuntimeError(f"Cannot open VideoWriter for {path}")


def _xyz_cols(a: np.ndarray, count: int) -> list[str]:
    if len(a) != count:
        return [""] * (count * 3)
    return [repr(float(v)) for row in a for v in row[:3]]


def _xyz_json(a: np.ndarray, count: int):
    if len(a) != count:
        return None
    return [{"x": float(r[0]), "y": float(r[1]), "z": float(r[2])} for r in a]


def _pose_json(a: np.ndarray):
    if len(a) != POSE_COUNT:
        return None
    return [{"x": float(r[0]), "y": float(r[1]), "z": float(r[2]), "visibility": float(r[3])} for r in a]


def _person_json(q: Person) -> dict:
    d = {"pose": _pose_json(q.pose), "face": _xyz_json(q.face, FACE_COUNT),
         "left": _xyz_json(q.left_hand, HAND_COUNT), "right": _xyz_json(q.right_hand, HAND_COUNT)}
    if q.bbox is not None and q.slot > 0:
        d["bbox"] = [float(v) for v in q.bbox]
        d["slot"] = int(q.slot)
        if len(q.pose_world) == POSE_COUNT:
            d["world"] = _xyz_json(q.pose_world, POSE_COUNT)
        for key in ("distance_m", "shoulder_m"):
            if getattr(q, key) is not None:
                d[key] = round(float(getattr(q, key)), 4)
    return d


class _JsonArrayWriter:
    """JSON の配列を 1 要素ずつファイルへ書き足す（全フレーム分をメモリに溜めない）．
    書き上がったファイルは json.dump(配列, indent=2) と同じ文字列になる."""

    def __init__(self, path: Path):
        self.path = path
        self._f = open(path, "w", encoding="utf-8")
        self._count = 0

    def append(self, item):
        self.write(self.encode(item))

    @staticmethod
    def encode(item) -> str:
        """要素を書く文字列にする（書く前に全部の要素を作っておけるように write と分ける）."""
        return "\n".join("  " + line for line in json.dumps(item, indent=2).split("\n"))

    def write(self, text: str):
        self._f.write(("[\n" if self._count == 0 else ",\n") + text)
        self._count += 1

    def close(self):
        if self._f.closed:
            return
        try:
            self._f.write("\n]" if self._count else "[]")
        finally:
            self._f.close()     # 書けなくても（ディスクが一杯など）ファイルは閉じる

    def abandon(self):
        """書きかけのファイルを閉じて消す."""
        if not self._f.closed:
            self._f.close()
        self.path.unlink(missing_ok=True)


class Recorder:
    def __init__(self, output_root: Path, stem: str, size: tuple[int, int], fps: float = 30.0,
                 multi_person: bool = False):
        self.stem = stem
        self.size = size
        self.multi_person = multi_person
        self.frame_count = 0
        self.finish_error: str | None = None      # finish で閉じられなかった書き出しがあればその理由
        self.skipped_video_frames = 0
        root = Path(output_root)
        self.csv_dir = root / "csv" / stem
        self.json_dir = root / "json" / stem
        for d in (self.csv_dir, self.json_dir, root / "video_raw", root / "video_overlay", root / "video_skeleton"):
            d.mkdir(parents=True, exist_ok=True)
        self.raw_url = root / "video_raw" / f"{stem}_raw.mp4"
        self.overlay_url = root / "video_overlay" / f"{stem}_overlay.mp4"
        self.skeleton_url = root / "video_skeleton" / f"{stem}_skeleton.mp4"
        self.depth_on = False       # 深度推定を使ったか（Pipeline が設定する．1 人モードで {stem}_depth.json を書く）
        # 途中で失敗したら，それまでに開いたものを閉じて，書きかけ（空）のファイルを消す
        self._writers: list[tuple[cv2.VideoWriter, Path]] = []
        self._files: list = []
        self._json: list[_JsonArrayWriter] = []
        try:
            self._open(fps, size)
        except BaseException:
            self.discard()
            raise

    def _open(self, fps: float, size: tuple[int, int]):
        stem = self.stem
        # 動画はフレーム間隔が一定でないため，公称 fps で書く（時刻は CSV の timestamp_ms が正）
        for name, url in (("_raw", self.raw_url), ("_overlay", self.overlay_url), ("_skeleton", self.skeleton_url)):
            self._writers.append((open_writer(url, fps, size), url))
            setattr(self, name, self._writers[-1][0])

        def open_csv(name: str):
            path = self.csv_dir / f"{stem}_{name}.csv"
            f = open(path, "w", newline="", encoding="utf-8")
            self._files.append((f, path))
            return f

        def open_json(name: str) -> _JsonArrayWriter:
            w = _JsonArrayWriter(self.json_dir / f"{stem}_{name}.json")
            self._json.append(w)
            return w

        self._face_f = open_csv("face")
        self._hand_f = open_csv("hand")
        self._pose_f = open_csv("pose")
        self._metrics_f = open_csv("metrics")
        self._face_w = csv.writer(self._face_f, lineterminator="\n")
        self._hand_w = csv.writer(self._hand_f, lineterminator="\n")
        self._pose_w = csv.writer(self._pose_f, lineterminator="\n")
        self._metrics_w = csv.writer(self._metrics_f, lineterminator="\n")
        self._face_w.writerow(["frame", "timestamp_ms"] + [f"lm_{i}_{c}" for i in range(FACE_COUNT) for c in "xyz"])
        self._hand_w.writerow(["frame", "timestamp_ms"]
                              + [f"{s}_{i}_{c}" for s in ("left", "right") for i in range(HAND_COUNT) for c in "xyz"])
        self._pose_w.writerow(["frame", "timestamp_ms"]
                              + [f"lm_{i}_{c}" for i in range(POSE_COUNT) for c in ("x", "y", "z", "visibility")])
        self._metrics_w.writerow(["frame", "timestamp_ms"] + KINDS)
        # JSON はフレームごとに書き足す（停止時にまとめて書かない）．depth.json は書くかどうかが停止時に決まる
        # （depth_on は録画中に立つ）ので 1 人モードでは常に書き，使わなかったら停止時に消す
        self._json_face = open_json("face")
        self._json_hand = open_json("hand")
        self._json_pose = open_json("pose")
        self._json_people = open_json("people") if self.multi_person else None
        self._json_depth = None if self.multi_person else open_json("depth")
        # 同じ名前を別の人数のモードで処理し直すとき，前の録画の people.json（1 人モード）・depth.json（複数人モード）を
        # 開いた時点で消す（finish の前に落ちても，新しい録画に古い人物の枠や距離を再生しないように）
        stale = "depth" if self.multi_person else "people"
        (self.json_dir / f"{stem}_{stale}.json").unlink(missing_ok=True)

    def discard(self):
        """書き出しをやめて，この Recorder が書いたファイルを消す（開始の失敗や，記録できたフレームが無いとき）."""
        for w, url in self._writers:
            w.release()
            url.unlink(missing_ok=True)
        for f, path in self._files:
            f.close()
            path.unlink(missing_ok=True)
        for j in self._json:
            j.abandon()

    def append(self, frame: Frame, background: np.ndarray | None, metrics: dict[str, float]):
        """1 フレームを書き足す．画像と行を先に全部作ってから書く（作る途中で失敗したら何も書かず，
        動画・CSV・JSON の行がずれないように）."""
        p = frame.person
        i, ts = self.frame_count, frame.timestamp_ms
        images = []
        for img in (renderer.compose(None, background, self.size), renderer.compose(frame, background, self.size),
                    renderer.compose(frame, None, self.size)):
            if img.shape[1] != self.size[0] or img.shape[0] != self.size[1]:
                img = cv2.resize(img, self.size)
            images.append(img)
        rows = [
            (self._face_w, [i, ts] + _xyz_cols(p.face, FACE_COUNT)),
            (self._hand_w, [i, ts] + _xyz_cols(p.left_hand, HAND_COUNT) + _xyz_cols(p.right_hand, HAND_COUNT)),
            (self._pose_w, [i, ts] + ([repr(float(v)) for row in p.pose for v in row] if p.has_pose
                                      else [""] * (POSE_COUNT * 4))),
            (self._metrics_w, [i, ts] + [repr(float(metrics[k])) if k in metrics else "" for k in KINDS]),
        ]
        items = [
            (self._json_face, {"frame": i, "timestamp_ms": ts, "landmarks": _xyz_json(p.face, FACE_COUNT)}),
            (self._json_hand, {"frame": i, "timestamp_ms": ts,
                               "left": _xyz_json(p.left_hand, HAND_COUNT), "right": _xyz_json(p.right_hand, HAND_COUNT)}),
            (self._json_pose, {"frame": i, "timestamp_ms": ts, "landmarks": _pose_json(p.pose)}),
        ]
        if self.multi_person:
            people = ([p] if p.has_pose else []) + list(frame.others)
            items.append((self._json_people, {"frame": i, "timestamp_ms": ts,
                                              "people": [_person_json(q) for q in people]}))
        else:
            row = {"frame": i, "timestamp_ms": ts}
            for key in ("distance_m", "shoulder_m"):
                if getattr(p, key) is not None:
                    row[key] = round(float(getattr(p, key)), 4)
            items.append((self._json_depth, row))
        texts = [(j, j.encode(item)) for j, item in items]
        for (writer, _), img in zip(self._writers, images):
            writer.write(img)
        for w, r in rows:
            w.writerow(r)
        for j, text in texts:
            j.write(text)
        self.frame_count += 1

    def finish(self):
        """書き出しをすべて閉じる．1 つが失敗しても（ディスクが一杯など）残りは必ず閉じ，最初の失敗を
        finish_error に残す（例外にはしない．それまでのフレームは保存されているので，呼び出し側が録画として扱える）."""
        errors: list[Exception] = []

        def attempt(fn, *args):
            try:
                fn(*args)
            except Exception as e:
                errors.append(e)

        for w, _ in self._writers:
            attempt(w.release)
        for f, _ in self._files:
            attempt(f.close)
        for j in self._json:
            if j is not self._json_depth:
                attempt(j.close)
        if self._json_depth is not None and self.depth_on:
            attempt(self._json_depth.close)
        else:
            # 深度推定を使わなかった（または複数人モード）．同じ名前で深度なしに処理し直したとき，古い距離を再生しないように
            if self._json_depth is not None:
                attempt(self._json_depth.abandon)
            attempt((self.json_dir / f"{self.stem}_depth.json").unlink, True)
        if not self.multi_person:
            # 同じ名前を複数人で処理した後に 1 人で処理し直したとき，古い人物ごとの枠と指標を再生しないように
            # （再生側は people.json の有無で複数人の録画とみなす）
            attempt((self.json_dir / f"{self.stem}_people.json").unlink, True)
        if errors:
            self.finish_error = f"{type(errors[0]).__name__}: {errors[0]}"

    @property
    def output_paths(self) -> list[Path]:
        return [self.csv_dir, self.json_dir, self.raw_url, self.overlay_url, self.skeleton_url]
