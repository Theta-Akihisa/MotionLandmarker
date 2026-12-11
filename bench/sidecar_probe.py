"""サイドカー（landmarker.py）に Swift 版と同じプロトコルで画像を流し，起動時間と要求→応答の時間を測る.

サイドカーの環境（cv2 と numpy がある）で動かす（run.py が呼ぶ）：
  python bench/sidecar_probe.py startup <sidecarDir> <clip> [--multi] [--depth] [--json f]
  python bench/sidecar_probe.py requests <sidecarDir> <clip> --style import|live [--multi] [--depth] [--frames 200] [--json f]

起動は Swift 版（LandmarkerClient.start）と同じ `uv run --project <dir> --python 3.12 landmarker.py`（cwd は <dir>，
PYTHONUNBUFFERED=1）．画像は Swift 版に合わせて，動画の処理（import）は幅 640 に INTER_AREA で縮小した BMP，ライブ（live）は
深度推定なしなら幅 640 の JPEG（品質 85），深度推定ありなら BMP．画像は測る前に全部作っておく（このプローブの符号化は測らない）.
import は応答が来たらすぐ次を送る（深度推定は毎フレーム同期）．live は元の fps の実時間で，応答が来てから届いている最新の
フレームを送る（Swift 版のライブと同じく 1 つずつ．深度推定は別スレッドで間引く）.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

DEPTH_CONTROL, DEPTH_ON, DEPTH_SYNC = 16, 1, 2
RESET_CONTROL = 3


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


class Sidecar:
    def __init__(self, project: Path, stderr_path: Path | None = None, extra_env: dict | None = None):
        uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
        env = dict(os.environ)
        env.pop("VIRTUAL_ENV", None)
        env["PATH"] = ":".join([str(Path(uv).parent), "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin",
                                env.get("PATH", "")])
        env["PYTHONUNBUFFERED"] = "1"
        env.update(extra_env or {})
        self.err = open(stderr_path or os.devnull, "wb")
        self.t0 = time.perf_counter()
        self.proc = subprocess.Popen([uv, "run", "--project", str(project), "--python", "3.12", "landmarker.py"],
                                     cwd=project, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err)
        self.t_pid = self.t_ready = None
        while self.t_ready is None:
            obj = self.read()
            if "pid" in obj and self.t_pid is None:
                self.t_pid = time.perf_counter()
            if obj.get("ready"):
                self.t_ready = time.perf_counter()

    def read(self) -> dict:
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"サイドカーが終了しました（{self.proc.poll()}）")
        return json.loads(line)

    def send(self, ts: int, payload: bytes = b""):
        self.proc.stdin.write(struct.pack(">IQ", len(payload), ts) + payload)
        self.proc.stdin.flush()

    def control(self, value: int) -> tuple[dict, float]:
        s = time.perf_counter()
        self.send(value)
        r = self.read()
        return r, time.perf_counter() - s

    def frame(self, ts: int, payload: bytes) -> tuple[dict, float]:
        s = time.perf_counter()
        self.send(ts, payload)
        r = self.read()
        return r, (time.perf_counter() - s) * 1000

    def close(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.err.close()


def encode_frames(clip: str, style: str, depth: bool, limit: int | None = None):
    import cv2
    cap = cv2.VideoCapture(clip)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = []
    while limit is None or len(out) < limit:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        dw = min(640, w)
        dh = max(1, int(round(h * dw / w)))
        if style == "live" and not depth:
            small = cv2.resize(f, (dw, dh), interpolation=cv2.INTER_LINEAR)
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        else:
            small = cv2.resize(f, (dw, dh), interpolation=cv2.INTER_AREA) if dw != w else f
            ok, buf = cv2.imencode(".bmp", small)
        out.append(buf.tobytes())
    cap.release()
    return out, fps


def setup(sc: Sidecar, multi: bool, depth: bool, sync: bool) -> dict:
    times = {}
    if multi:
        r, t = sc.control(2)
        times["mode_switch_s"] = round(t, 3)
        if r.get("error"):
            raise RuntimeError(f"mode: {r}")
    if depth:
        r, t = sc.control(DEPTH_CONTROL + DEPTH_ON + (DEPTH_SYNC if sync else 0))
        times["depth_config_s"] = round(t, 3)
        if not r.get("depth", {}).get("on"):
            raise RuntimeError(f"depth: {r}")
    r, t = sc.control(RESET_CONTROL)
    times["reset_s"] = round(t, 3)
    return times


def cmd_startup(a) -> dict:
    payloads, fps = encode_frames(a.clip, "import", a.depth, limit=2)
    sc = Sidecar(Path(a.sidecar), Path(a.stderr) if a.stderr else None)
    res = {"multi": a.multi, "depth": a.depth,
           "spawn_to_pid_s": round(sc.t_pid - sc.t0, 3), "spawn_to_ready_s": round(sc.t_ready - sc.t0, 3)}
    res.update(setup(sc, a.multi, a.depth, sync=True))
    r, ms = sc.frame(0, payloads[0])
    res["first_frame_s"] = round(ms / 1000, 3)
    res["spawn_to_first_result_s"] = round(time.perf_counter() - sc.t0, 3)
    sc.close()
    return res


def cmd_requests(a) -> dict:
    # live は実時間で流すので，遅いケースでは送る数より多くのフレームが要る（最大 60 秒分）．クリップの終わりで止める
    payloads, fps = encode_frames(a.clip, a.style, a.depth,
                                  limit=(a.warmup + a.frames) if a.style == "import" else 1800)
    sc = Sidecar(Path(a.sidecar), Path(a.stderr) if a.stderr else None)
    setup_times = setup(sc, a.multi, a.depth, sync=(a.style == "import"))
    rtt, depth_ms, errors = [], [], 0
    period = 1.0 / fps
    ts = 0
    n = a.warmup + a.frames
    if a.style == "import":
        for i in range(n):
            ts = int(round(i * 1000 / fps))
            r, ms = sc.frame(ts, payloads[i % len(payloads)])
            errors += int("error" in r)
            if i >= a.warmup:
                rtt.append(ms)
                d = (r.get("depth") or {}).get("ms")
                if d:
                    depth_ms.append(d)
        dropped = 0
    else:
        t0 = time.perf_counter()
        last = -1
        sent = 0
        dropped = 0
        while sent < n:
            now = time.perf_counter() - t0
            index = int(now / period)
            if index >= len(payloads):
                break               # 先頭へ戻らない（不連続で検出器の追跡が乱れるため）
            if index == last:
                time.sleep(max(0.0, (index + 1) * period - now))
                continue
            if sent >= a.warmup:
                dropped += max(0, index - last - 1)
            last = index
            r, ms = sc.frame(int(now * 1000), payloads[index % len(payloads)])
            errors += int("error" in r)
            sent += 1
            if sent > a.warmup:
                rtt.append(ms)
                d = (r.get("depth") or {}).get("ms")
                if d:
                    depth_ms.append(d)
    sc.close()
    return {"style": a.style, "multi": a.multi, "depth": a.depth, "clip": a.clip, "fps_source": fps,
            "payload_kb": round(sum(map(len, payloads)) / len(payloads) / 1024, 1),
            "rtt_ms": pct(rtt), "depth_ms_reported": pct(depth_ms) if depth_ms else None,
            "frames_dropped": dropped, "errors": errors, "setup": setup_times}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["startup", "requests"])
    ap.add_argument("sidecar")
    ap.add_argument("clip")
    ap.add_argument("--style", choices=["import", "live"], default="import")
    ap.add_argument("--multi", action="store_true")
    ap.add_argument("--depth", action="store_true")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--stderr")
    ap.add_argument("--json")
    a = ap.parse_args()
    res = cmd_startup(a) if a.what == "startup" else cmd_requests(a)
    print(json.dumps(res, ensure_ascii=False))
    if a.json:
        Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
