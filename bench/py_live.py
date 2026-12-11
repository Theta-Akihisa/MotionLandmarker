"""Python 版のライブ相当の遅延（Pipeline.process の 1 フレームの時間）と起動時間.

測る対象の Python 版の環境で動かす（run.py latency / startup が呼ぶ）：
  python bench/py_live.py latency <repo>/python <clip> [--multi] [--depth] [--seconds 10] [--warmup 30] [--json f]
  python bench/py_live.py startup <repo>/python <clip> [--multi] [--depth] [--json f]

latency：クリップのフレームを先にメモリへ読み込み，元の fps の実時間で流す（カメラと同じく，処理が遅れたら間のフレームを捨てて
最新のフレームを処理する．時刻は経過時間の ms）．表示は GUI の既定と同じ overlay で描く（録画はしない）．深度推定はカメラ映像と
同じく別スレッドで間引いて推定する（depth_sync=False）．最初の warmup フレームは数えない（起動時間に入れる）．
startup：新しいプロセスで，import → Pipeline() → prepare()（GUI の起動と同じくダミーで検出器を作る）→ 最初の本物のフレームの結果
（深度推定を使うなら最初の深度マップが使われたフレームまで）．環境変数 ML_BENCH_T0（time.time()）があればプロセスの起動からも測る.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def load_frames(clip: str, limit: int | None = None, seconds: float | None = None):
    import cv2
    cap = cv2.VideoCapture(clip)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if seconds is not None:
        limit = int(seconds * fps) + 1
    frames = []
    while limit is None or len(frames) < limit:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, fps


def pct(values, ps=(50, 95, 99)):
    v = sorted(values)
    if not v:
        return {}
    out = {}
    for p in ps:
        k = (len(v) - 1) * p / 100
        lo, hi = int(k), min(int(k) + 1, len(v) - 1)
        out[f"p{p}"] = round(v[lo] + (v[hi] - v[lo]) * (k - lo), 3)
    out["mean"] = round(sum(v) / len(v), 3)
    out["max"] = round(v[-1], 3)
    out["n"] = len(v)
    return out


def latency(a) -> dict:
    from motionlandmarker.pipeline import Pipeline
    from motionlandmarker.detectors import MODE_MULTI, MODE_SINGLE
    # 準備のフレームを処理する時間（複数人は 1 フレーム数百 ms）を見込んで，必要な分だけ読み込む（クリップの終わりから
    # 先頭へ戻る不連続を通らないよう，読み込んだフレームを使い切ったら止める）
    frames, fps = load_frames(a.clip, seconds=a.seconds + 10)
    pipe = Pipeline(MODE_MULTI if a.multi else MODE_SINGLE)
    pipe.frame_size = (frames[0].shape[1], frames[0].shape[0])
    pipe.set_depth(a.depth)
    pipe.prepare()
    # 準備：最初の warmup フレームを実時間で流す（数えない）
    period = 1.0 / fps
    times, depth_used, dropped = [], 0, 0
    n_total = a.warmup + int(a.seconds * fps)
    t0 = time.perf_counter()
    last_index = -1
    processed = 0
    t_measure = t0
    while True:
        now = time.perf_counter() - t0
        index = int(now / period)          # 今の時刻に届いているフレーム（カメラの最新）
        if index >= n_total or index >= len(frames):
            break
        if index == last_index:
            time.sleep(max(0.0, (index + 1) * period - now))
            continue
        dropped += max(0, index - last_index - 1) if processed >= a.warmup else 0
        last_index = index
        frame = frames[index % len(frames)]
        ts = int(round(now * 1000))
        s = time.perf_counter()
        r = pipe.process(frame, ts)
        dt = (time.perf_counter() - s) * 1000
        processed += 1
        if processed == a.warmup:
            t_measure = time.perf_counter()
        if processed > a.warmup:
            times.append(dt)
            depth_used += int(pipe.depth_used)
    elapsed = time.perf_counter() - (t_measure if a.warmup else t0)
    pipe.close()
    counted = len(times)
    return {"clip": a.clip, "multi": a.multi, "depth": a.depth, "fps_source": fps,
            "process_ms": pct(times), "frames_processed": counted,
            "frames_offered": int(a.seconds * fps), "frames_dropped": dropped,
            "achieved_fps": round(counted / max(1e-9, elapsed), 2),
            "depth_used_frames": depth_used, "live_style": "overlay"}


def startup(a) -> dict:
    t0_env = float(os.environ.get("ML_BENCH_T0", "0") or 0)
    t_proc = time.time()
    s0 = time.perf_counter()
    from motionlandmarker.pipeline import Pipeline
    from motionlandmarker.detectors import MODE_MULTI, MODE_SINGLE
    import numpy as np  # noqa: F401
    s_import = time.perf_counter()
    frames, fps = load_frames(a.clip, limit=60)
    s_frames = time.perf_counter()
    pipe = Pipeline(MODE_MULTI if a.multi else MODE_SINGLE)
    pipe.frame_size = (frames[0].shape[1], frames[0].shape[0])
    pipe.set_depth(a.depth)
    s_pipe = time.perf_counter()
    pipe.prepare()
    s_prepare = time.perf_counter()
    pipe.process(frames[0], 0)
    s_first = time.perf_counter()
    first_depth = None
    if a.depth:
        # 深度推定は別スレッド．最初の深度マップが検出に使われたフレームまで（実時間で流す）
        i = 1
        deadline = time.perf_counter() + 300
        while time.perf_counter() < deadline:
            ts = int((time.perf_counter() - s_prepare) * 1000)
            pipe.process(frames[i % len(frames)], ts)
            i += 1
            if pipe.depth_used:
                first_depth = time.perf_counter()
                break
            time.sleep(1 / fps)
    pipe.close()
    rel = lambda t: round((t - s_prepare) if t else 0, 3)  # noqa: E731
    out = {
        "multi": a.multi, "depth": a.depth,
        "spawn_to_main_s": round(t_proc - t0_env, 3) if t0_env else None,
        "imports_s": round(s_import - s0, 3),
        "pipeline_ctor_s": round(s_pipe - s_frames, 3),
        "prepare_s (model load + dummy frame)": round(s_prepare - s_pipe, 3),
        "first_frame_s": round(s_first - s_prepare, 3),
        "init_to_first_result_s": round(s_first - s_frames, 3),
        "spawn_to_first_result_s": round(time.time() - t0_env - (time.perf_counter() - s_first), 3) if t0_env else None,
    }
    if a.depth:
        out["prepare_to_first_depth_s"] = rel(first_depth) if first_depth else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["latency", "startup"])
    ap.add_argument("pkg_root")
    ap.add_argument("clip")
    ap.add_argument("--multi", action="store_true")
    ap.add_argument("--depth", action="store_true")
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--json")
    a = ap.parse_args()
    sys.path.insert(0, a.pkg_root)
    res = latency(a) if a.what == "latency" else startup(a)
    import motionlandmarker
    assert Path(motionlandmarker.__file__).resolve().is_relative_to(Path(a.pkg_root).resolve()), motionlandmarker.__file__
    res["package"] = str(Path(motionlandmarker.__file__).parent)
    print(json.dumps(res, ensure_ascii=False))
    if a.json:
        Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
