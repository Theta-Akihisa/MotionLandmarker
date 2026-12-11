"""Python 版の動画の処理（import）の段階別の時間（壁時計）.

測る対象の Python 版の環境で動かす（run.py stages が呼ぶ）：
  python bench/py_stages.py <repo>/python <clip> <出力先> [--multi] [--depth] [--json 結果.json]

リポジトリのコードは変えず，関数を時間を測る包みに差し替えて import_video を動かす．段階は入れ子を除いた時間
（親の段階からは子の時間を引く）なので合計が全体になる．cProfile と違い Python の部分だけが膨らむことはない
（包みの数は 1 フレームに数十回なので，その分のずれは小さい）.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path


class Stages:
    """入れ子を除いた（exclusive）時間を段階ごとに集める（1 スレッド．import は全部メインスレッドで動く）."""

    def __init__(self):
        self.stack: list[list] = []      # [段階, 再開した時刻]
        self.excl: dict[str, float] = defaultdict(float)
        self.calls: dict[str, int] = defaultdict(int)

    def enter(self, label: str):
        t = time.perf_counter()
        if self.stack:
            top = self.stack[-1]
            self.excl[top[0]] += t - top[1]
        self.stack.append([label, t])

    def leave(self):
        t = time.perf_counter()
        label, start = self.stack.pop()
        self.excl[label] += t - start
        self.calls[label] += 1
        if self.stack:
            self.stack[-1][1] = t

    def top(self) -> str | None:
        return self.stack[-1][0] if self.stack else None

    def wrap(self, label, fn):
        """label は文字列か，親の段階を受け取って段階の名前を返す関数."""
        st = self

        def wrapped(*a, **k):
            st.enter(label(st.top()) if callable(label) else label)
            try:
                return fn(*a, **k)
            finally:
                st.leave()
        wrapped.__wrapped__ = fn
        return wrapped

    def patch(self, owner, name, label):
        setattr(owner, name, self.wrap(label, getattr(owner, name)))


class _Proxy:
    """モジュールや C の型のオブジェクトを包み，指定の属性だけ差し替える."""

    def __init__(self, inner, **overrides):
        self._inner = inner
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg_root")
    ap.add_argument("clip")
    ap.add_argument("out")
    ap.add_argument("--multi", action="store_true")
    ap.add_argument("--depth", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    sys.path.insert(0, a.pkg_root)
    t_start = time.perf_counter()
    import cv2
    import motionlandmarker
    from motionlandmarker import importer, pipeline, detectors, depth as D, metrics, normalize, renderer, recorder
    from motionlandmarker.detectors import MODE_MULTI, MODE_SINGLE
    assert Path(motionlandmarker.__file__).resolve().is_relative_to(Path(a.pkg_root).resolve()), motionlandmarker.__file__
    t_imported = time.perf_counter()

    st = Stages()
    # 読み出し（cv2.VideoCapture.read）
    real_vc = cv2.VideoCapture

    def video_capture(*args, **kw):
        cap = real_vc(*args, **kw)
        return _Proxy(cap, read=st.wrap("decode (VideoCapture.read)", cap.read))
    importer.cv2 = _Proxy(cv2, VideoCapture=video_capture)
    # 縮小と色変換（pipeline.process の cv2.resize / cv2.cvtColor）
    pipeline.cv2 = _Proxy(cv2, resize=st.wrap("preprocess (resize+cvtColor)", cv2.resize),
                          cvtColor=st.wrap("preprocess (resize+cvtColor)", cv2.cvtColor))
    st.patch(pipeline.Pipeline, "process", "pipeline.process (rest)")
    st.patch(detectors.Detector, "detect", "detector (rest: crop, transform, slots)")
    st.patch(detectors.Holistic, "detect", "MediaPipe Holistic")
    if a.multi:
        from ultralytics.engine.model import Model
        st.patch(Model, "track", "YOLO track")
    st.patch(D.DepthModel, "__init__", "depth model load")
    st.patch(D.DepthModel, "estimate", "depth inference (Depth Pro 2)")
    for name in ("torso_geometry", "chest_depth", "mask_crop", "mask_behind", "crops_overlap"):
        if hasattr(D, name):
            st.patch(D, name, "depth geometry")
    st.patch(metrics, "compute", "metrics")
    st.patch(metrics, "normalize", "normalize")
    for name in ("normalize", "retarget", "bone_angle_diffs", "joint_offsets"):
        st.patch(normalize, name, "normalize")

    def render_label(parent):
        return "render (recording videos)" if parent and parent.startswith("record") else "render (display image, unused by import)"
    for name in ("compose", "person_tiles", "overlay_view"):
        st.patch(renderer, name, render_label)
    real_open_writer = recorder.open_writer

    def open_writer(*args, **kw):
        w = real_open_writer(*args, **kw)
        return _Proxy(w, write=st.wrap("record: video encode (VideoWriter.write)", w.write))
    recorder.open_writer = open_writer
    st.patch(recorder.Recorder, "append", "record: CSV/JSON + rest")
    st.patch(recorder.Recorder, "finish", "record: finish (close files)")
    st.patch(recorder.Recorder, "__init__", "record: open")

    t0 = time.perf_counter()
    pipe = pipeline.Pipeline(MODE_MULTI if a.multi else MODE_SINGLE)
    pipe.set_depth(a.depth)
    t_pipe = time.perf_counter()
    st.enter("import_video (rest)")
    r = importer.import_video(Path(a.clip), Path(a.out), pipe, multi_person=a.multi)
    st.leave()
    t_done = time.perf_counter()
    pipe.close()
    total = t_done - t_pipe
    stages = sorted(st.excl.items(), key=lambda kv: -kv[1])
    res = {
        "clip": a.clip, "multi": a.multi, "depth": a.depth, "frames": r.frame_count,
        "imports_s": round(t_imported - t_start, 3), "pipeline_init_s": round(t_pipe - t0, 3),
        "import_video_s": round(total, 3),
        "stages": [{"stage": k, "s": round(v, 4), "pct": round(100 * v / total, 2), "calls": st.calls[k],
                    "ms_per_frame": round(1000 * v / max(1, r.frame_count + 1), 3)} for k, v in stages],
    }
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
