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


def _xyz_cols(a: np.ndarray, count: int) -> list:
    if len(a) != count:
        return [""] * (count * 3)
    # csv は float を repr と同じ文字列で書く（Python の float にしてから渡す）
    return np.asarray(a, np.float64)[:, :3].ravel().tolist()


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


# ---------------------------------------------------------------- JSON の要素をテンプレートで作る
# json.dumps(indent=2) は純 Python で遅い（顔 478 点・複数人で 1 フレーム数十 ms）．要素の形（部位の有無など）ごとに，
# 値の位置を %r にした文字列を json.dumps で 1 回作って覚え，値を流し込む（float の %r は json.dumps と同じ文字列）．
# NaN・inf を含む要素は json.dumps が NaN・Infinity と書くので，その要素だけ今までどおり json.dumps で作る．

_SLOT = "\x00"                         # テンプレートを作るときの値の印（キーには現れない）
_SLOT_JSON = json.dumps(_SLOT)
_XYZ = ("x", "y", "z")
_XYZV = ("x", "y", "z", "visibility")
_templates: dict = {}


def _template(key, skeleton) -> str:
    """skeleton()（値の位置に _SLOT を置いた要素）を書く文字列にし，値の位置を %r にしたもの（key ごとに覚える）."""
    t = _templates.get(key)
    if t is None:
        t = _templates[key] = _JsonArrayWriter.encode(skeleton()).replace("%", "%%").replace(_SLOT_JSON, "%r")
    return t


def _points_skeleton(a: np.ndarray | None, cols: tuple[str, ...]):
    return None if a is None else [dict.fromkeys(cols, _SLOT)] * len(a)


def _points(a: np.ndarray, count: int, cols: tuple[str, ...]) -> np.ndarray | None:
    """部位の点（count 点でなければ None）．書く列だけにした float の配列."""
    return np.asarray(a, np.float64)[:, :len(cols)] if len(a) == count else None


def _plain_ints(i, ts) -> bool:
    """frame と timestamp_ms が Python の int か（%r が json.dumps と同じ文字列になる．bool・numpy の整数・float は
    json.dumps の経路で作る）."""
    return type(i) is int and type(ts) is int


def _finite(*arrays) -> bool:
    return all(a is None or np.isfinite(a).all() for a in arrays)


def _values(*arrays) -> list:
    out = []
    for a in arrays:
        if a is not None:
            out += a.ravel().tolist()
    return out


def _face_text(i: int, ts: int, p: Person) -> str:
    a = _points(p.face, FACE_COUNT, _XYZ)
    if not (_plain_ints(i, ts) and _finite(a)):
        return _JsonArrayWriter.encode({"frame": i, "timestamp_ms": ts, "landmarks": _xyz_json(p.face, FACE_COUNT)})
    t = _template(("face", a is None), lambda: {"frame": _SLOT, "timestamp_ms": _SLOT,
                                                "landmarks": _points_skeleton(a, _XYZ)})
    return t % (i, ts, *_values(a))


def _hand_text(i: int, ts: int, p: Person) -> str:
    left, right = _points(p.left_hand, HAND_COUNT, _XYZ), _points(p.right_hand, HAND_COUNT, _XYZ)
    if not (_plain_ints(i, ts) and _finite(left, right)):
        return _JsonArrayWriter.encode({"frame": i, "timestamp_ms": ts, "left": _xyz_json(p.left_hand, HAND_COUNT),
                                        "right": _xyz_json(p.right_hand, HAND_COUNT)})
    t = _template(("hand", left is None, right is None),
                  lambda: {"frame": _SLOT, "timestamp_ms": _SLOT,
                           "left": _points_skeleton(left, _XYZ), "right": _points_skeleton(right, _XYZ)})
    return t % (i, ts, *_values(left, right))


def _pose_text(i: int, ts: int, p: Person) -> str:
    a = _points(p.pose, POSE_COUNT, _XYZV)
    if not (_plain_ints(i, ts) and _finite(a)):
        return _JsonArrayWriter.encode({"frame": i, "timestamp_ms": ts, "landmarks": _pose_json(p.pose)})
    t = _template(("pose", a is None), lambda: {"frame": _SLOT, "timestamp_ms": _SLOT,
                                                "landmarks": _points_skeleton(a, _XYZV)})
    return t % (i, ts, *_values(a))


def _people_parts():
    """people.json の要素の先頭と末尾（人物の部分を除く．先頭は frame と timestamp_ms の %r を含む）と，人物の字下げ."""
    t = _templates.get("people")
    if t is None:
        mark = "\x01"
        text = _JsonArrayWriter.encode({"frame": _SLOT, "timestamp_ms": _SLOT, "people": [mark]})
        line = next(x for x in text.split("\n") if x.endswith(json.dumps(mark)))
        indent = line[:len(line) - len(json.dumps(mark))]
        head, tail = text.split(line)
        t = _templates["people"] = (head.replace("%", "%%").replace(_SLOT_JSON, "%r"), tail, indent)
    return t


def _person_text(q: Person, indent: str) -> str | None:
    """people.json の 1 人分（字下げ済み）．NaN・inf を含むなら None."""
    pose, face = _points(q.pose, POSE_COUNT, _XYZV), _points(q.face, FACE_COUNT, _XYZ)
    left, right = _points(q.left_hand, HAND_COUNT, _XYZ), _points(q.right_hand, HAND_COUNT, _XYZ)
    arrays = [pose, face, left, right]
    numbered = q.bbox is not None and q.slot > 0
    extra: list = []
    world = None
    present: tuple = ()
    if numbered:
        bbox = [float(v) for v in q.bbox]
        world = _points(q.pose_world, POSE_COUNT, _XYZ)
        dist = [round(float(getattr(q, k)), 4) if getattr(q, k) is not None else None
                for k in ("distance_m", "shoulder_m")]
        if not all(np.isfinite(v) for v in bbox + [v for v in dist if v is not None]):
            return None
        present = (len(bbox), world is None, dist[0] is None, dist[1] is None)
        extra = bbox
    if not _finite(*arrays, world):
        return None
    key = ("person", indent, pose is None, face is None, left is None, right is None, numbered, present)

    def skeleton():
        d = {"pose": _points_skeleton(pose, _XYZV), "face": _points_skeleton(face, _XYZ),
             "left": _points_skeleton(left, _XYZ), "right": _points_skeleton(right, _XYZ)}
        if numbered:
            d["bbox"] = [_SLOT] * len(extra)
            d["slot"] = _SLOT
            if world is not None:
                d["world"] = _points_skeleton(world, _XYZ)
            for k, v in zip(("distance_m", "shoulder_m"), dist):
                if v is not None:
                    d[k] = _SLOT
        return indent + json.dumps(d, indent=2).replace("\n", "\n" + indent)

    t = _templates.get(key)
    if t is None:
        t = _templates[key] = skeleton().replace("%", "%%").replace(_SLOT_JSON, "%r")
    values = _values(*arrays)
    if numbered:
        values += extra
        values.append(int(q.slot))
        values += _values(world)
        values += [v for v in dist if v is not None]
    return t % tuple(values)


def _people_text(i: int, ts: int, people: list[Person]) -> str:
    head, tail, indent = _people_parts()
    texts = [_person_text(q, indent) for q in people] if _plain_ints(i, ts) else [None]
    if not people or any(x is None for x in texts):
        return _JsonArrayWriter.encode({"frame": i, "timestamp_ms": ts, "people": [_person_json(q) for q in people]})
    return head % (i, ts) + ",\n".join(texts) + tail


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
            (self._pose_w, [i, ts] + (np.asarray(p.pose, np.float64).ravel().tolist() if p.has_pose
                                      else [""] * (POSE_COUNT * 4))),
            (self._metrics_w, [i, ts] + [repr(float(metrics[k])) if k in metrics else "" for k in KINDS]),
        ]
        texts = [(self._json_face, _face_text(i, ts, p)), (self._json_hand, _hand_text(i, ts, p)),
                 (self._json_pose, _pose_text(i, ts, p))]
        if self.multi_person:
            people = ([p] if p.has_pose else []) + list(frame.others)
            texts.append((self._json_people, _people_text(i, ts, people)))
        else:
            row = {"frame": i, "timestamp_ms": ts}
            for key in ("distance_m", "shoulder_m"):
                if getattr(p, key) is not None:
                    row[key] = round(float(getattr(p, key)), 4)
            texts.append((self._json_depth, _JsonArrayWriter.encode(row)))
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
