"""測定ハーネスの共通部分（パス，電源と他のプロセスの確認，プロセスツリーのメモリの標本，pty での実行）.

ハーネス自身の環境（bench/.venv，psutil）で動く．測る対象（Python 版・Swift 版・サイドカー）はそれぞれの環境で子プロセスとして動かす.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import pty
import re
import select
import shutil
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import psutil

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_REPO = BENCH_DIR.parent
UV = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
APP_SUPPORT = Path.home() / "Library/Application Support/MotionLandmarker"
BUNDLE_ID = "Theta-Akihisa.MotionLandmarker"


def data_root() -> Path:
    """クリップ・出力・環境の置き場所（リポジトリの外）．ML_BENCH_DATA か $CLAUDE_JOB_DIR/bench."""
    if os.environ.get("ML_BENCH_DATA"):
        return Path(os.environ["ML_BENCH_DATA"]).expanduser()
    if os.environ.get("CLAUDE_JOB_DIR"):
        return Path(os.environ["CLAUDE_JOB_DIR"]) / "bench"
    sys.exit("データの置き場所を ML_BENCH_DATA か CLAUDE_JOB_DIR で指定してください")


def clips_dir() -> Path:
    return data_root() / "clips"


def sidecar_dir() -> Path:
    return data_root() / "sidecar"


def ref_dir() -> Path:
    return data_root() / "ref"


def results_dir(label: str) -> Path:
    d = data_root() / "results" / label
    d.mkdir(parents=True, exist_ok=True)
    return d


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info(repo: Path) -> dict:
    def g(*args):
        try:
            return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return ""
    return {"path": str(repo), "head": g("rev-parse", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(g("status", "--porcelain", "--untracked-files=no"))}


# ---------------------------------------------------------------- 測定の前の確認

def check_ac_power() -> str:
    """AC 電源でなければ止める（測定値がバッテリーの省電力で変わるため）."""
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    first = out.splitlines()[0] if out else ""
    if "AC Power" not in first:
        raise SystemExit(f"AC 電源ではありません（{first!r}）．測定を止めます")
    return first


def foreign_processes(own_root: int | None = None) -> list[str]:
    """測定に割り込む他のプロセス（MotionLandmarker のアプリ・サイドカー・Python 版）．自分の子は除く."""
    mine = {os.getpid()}
    try:
        me = psutil.Process()
        mine |= {p.pid for p in me.children(recursive=True)}
        mine |= {p.pid for p in me.parents()}
    except psutil.Error:
        pass
    found = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        if p.info["pid"] in mine:
            continue
        cmd = " ".join(p.info.get("cmdline") or [])
        name = p.info.get("name") or ""
        if (name == "MotionLandmarker" or "landmarker.py" in cmd or "-m motionlandmarker" in cmd
                or "motionlandmarker.__main__" in cmd):
            found.append(f"{p.info['pid']} {cmd[:160]}")
    return found


# 他のプロセスがあるときに待つ秒数（run.py の --wait-others．0 なら待たずに止める）
WAIT_OTHERS_S = 0.0


def preflight(what: str, allow_others: bool = False) -> dict:
    """各測定の前：AC 電源と，他の MotionLandmarker のプロセスが無いことを確かめる（あれば止める．殺さない）．
    allow_others は時間を測らない照合（special）用：他のプロセスがあっても続ける（出力は決定的なので影響しない）．
    WAIT_OTHERS_S > 0 なら，他のプロセスが終わるのをその秒数まで待つ."""
    batt = check_ac_power()
    others = foreign_processes()
    if others and allow_others:
        return {"power": batt, "others": others, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    deadline = time.monotonic() + WAIT_OTHERS_S
    if others and WAIT_OTHERS_S > 0:
        print(f"{what}: 他の MotionLandmarker のプロセスが終わるのを待ちます（最大 {WAIT_OTHERS_S:.0f} 秒）", flush=True)
    while others and time.monotonic() < deadline:
        time.sleep(10)
        others = foreign_processes()
        if not others:
            time.sleep(5)                   # 終わった直後の後片付け（GPU の解放）を待つ
            others = foreign_processes()
    batt = check_ac_power()
    if others:
        raise SystemExit(f"{what}: 他の MotionLandmarker のプロセスが動いています（測定を止めます）:\n  " + "\n  ".join(others))
    load = os.getloadavg()
    return {"power": batt, "loadavg": [round(x, 2) for x in load], "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def app_state_snapshot() -> dict:
    """アプリの環境（UserDefaults，Application Support）が測定で変わっていないかを確かめるための要約."""
    d = subprocess.run(["defaults", "read", BUNDLE_ID], capture_output=True, text=True)
    entries = {}
    if APP_SUPPORT.exists():
        for p in sorted(APP_SUPPORT.iterdir()):
            st = p.stat()
            entries[p.name] = [st.st_size if p.is_file() else -1, int(st.st_mtime)]
        models = APP_SUPPORT / "models"
        if models.is_dir():
            for p in sorted(models.iterdir()):
                st = p.stat()
                entries["models/" + p.name] = [st.st_size, int(st.st_mtime)]
    return {"defaults_sha256": hashlib.sha256(d.stdout.encode()).hexdigest(), "app_support": entries}


# ---------------------------------------------------------------- メモリの標本（プロセスツリー全体）

class _RusageInfoV4(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(35)]


_libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
_RUSAGE_INFO_V4 = 4
# rusage_info_v4 の並び（uuid の後）：6 resident_size, 7 phys_footprint, 28 lifetime_max_phys_footprint
_F_RESIDENT, _F_FOOTPRINT, _F_LIFETIME_MAX = 6, 7, 28


def footprint(pid: int) -> tuple[int, int] | None:
    """(phys_footprint, lifetime_max_phys_footprint)．Metal / MPS の割り当ては RSS に出ないことがあるので footprint も見る."""
    info = _RusageInfoV4()
    if _libproc.proc_pid_rusage(ctypes.c_int(pid), ctypes.c_int(_RUSAGE_INFO_V4), ctypes.byref(info)) != 0:
        return None
    return getattr(info, f"f{_F_FOOTPRINT}"), getattr(info, f"f{_F_LIFETIME_MAX}")


class TreeSampler(threading.Thread):
    """root の PID から下のプロセスツリー全体の RSS と phys_footprint の合計を interval 秒ごとに測る."""

    def __init__(self, root_pid: int, interval: float = 0.2):
        super().__init__(daemon=True)
        self.root_pid = root_pid
        self.interval = interval
        self.samples: list[tuple[float, int, int, int]] = []   # (経過秒, RSS 合計, footprint 合計, プロセス数)
        self.lifetime_max: dict[int, tuple[str, int]] = {}     # pid -> (名前, 生涯の最大 footprint)
        self.names: dict[int, str] = {}
        self._stop = threading.Event()
        self.t0 = time.monotonic()

    def run(self):
        try:
            root = psutil.Process(self.root_pid)
        except psutil.Error:
            return
        while not self._stop.is_set():
            procs = [root]
            try:
                procs += root.children(recursive=True)
            except psutil.Error:
                pass
            rss = fp = n = 0
            for p in procs:
                try:
                    rss += p.memory_info().rss
                    n += 1
                    if p.pid not in self.names:
                        self.names[p.pid] = p.name()
                except psutil.Error:
                    continue
                f = footprint(p.pid)
                if f is not None:
                    fp += f[0]
                    self.lifetime_max[p.pid] = (self.names.get(p.pid, "?"), f[1])
            if n:
                self.samples.append((time.monotonic() - self.t0, rss, fp, n))
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        self.join(timeout=5)

    def summary(self) -> dict:
        mb = 1 / (1 << 20)
        if not self.samples:
            return {"peak_rss_mb": None, "peak_footprint_mb": None}
        by_name: dict[str, int] = {}
        for name, v in self.lifetime_max.values():
            by_name[name] = max(by_name.get(name, 0), v)
        return {
            "peak_rss_mb": round(max(s[1] for s in self.samples) * mb, 1),
            "peak_footprint_mb": round(max(s[2] for s in self.samples) * mb, 1),
            "max_procs": max(s[3] for s in self.samples),
            # 各プロセスの生涯の最大 footprint（カーネルの値．標本の間隔で取りこぼさない）．名前ごとの最大
            "lifetime_max_footprint_mb": {k: round(v * mb, 1) for k, v in sorted(by_name.items())},
            "samples": len(self.samples),
        }


# ---------------------------------------------------------------- 子プロセスの実行

@dataclass
class RunResult:
    cmd: list[str]
    returncode: int
    wall_s: float
    cpu_s: float                    # 子プロセスツリーのユーザー＋システム時間（待った子の分を含む）
    lines: list[tuple[float, str]]  # (開始からの秒, 標準出力の行)
    stderr_path: Path
    memory: dict = field(default_factory=dict)
    timeline: list = field(default_factory=list)   # [(秒, rss_mb, footprint_mb)]

    def progress(self) -> list[tuple[float, int, int]]:
        """「done/total」の行 → [(秒, done, total)]."""
        out = []
        for t, s in self.lines:
            m = re.fullmatch(r"(\d+)/(\d+)", s.strip())
            if m:
                out.append((t, int(m.group(1)), int(m.group(2))))
        return out

    def steady_fps(self) -> float | None:
        """最初と最後の進捗の行の間のフレーム数 / 時間（起動と終わりの書き出しを除いた処理の速さ）."""
        p = self.progress()
        if len(p) < 2 or p[-1][0] <= p[0][0]:
            return None
        return (p[-1][1] - p[0][1]) / (p[-1][0] - p[0][0])

    def first_progress_s(self) -> float | None:
        p = self.progress()
        return p[0][0] if p else None


def run_tree(cmd: list[str], env: dict | None = None, cwd: Path | None = None, stderr_path: Path | None = None,
             sample_interval: float = 0.2, timeline_every: float = 0.0, on_line=None, timeout: float = 7200) -> RunResult:
    """cmd を pty の標準出力で動かし（Swift の print がブロックでバッファされないように），行に時刻を付けて集める．
    プロセスツリー全体のメモリを標本する．timeline_every > 0 ならメモリの時系列も返す."""
    stderr_path = stderr_path or Path(os.devnull)
    master, slave = pty.openpty()
    err = open(stderr_path, "wb")
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=slave, stderr=err, env=env, cwd=cwd,
                            close_fds=True)
    os.close(slave)
    sampler = TreeSampler(proc.pid, sample_interval)
    sampler.t0 = t0
    sampler.start()
    lines: list[tuple[float, str]] = []
    buf = b""
    deadline = t0 + timeout
    while True:
        r, _, _ = select.select([master], [], [], 0.5)
        if r:
            try:
                data = os.read(master, 65536)
            except OSError:
                data = b""
            if not data:
                break
            buf += data
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                s = line.decode("utf-8", "replace").rstrip("\r")
                lines.append((time.monotonic() - t0, s))
                if on_line is not None:
                    on_line(s, proc)
        elif proc.poll() is not None:
            break
        if time.monotonic() > deadline:
            proc.kill()
            break
    if buf:
        lines.append((time.monotonic() - t0, buf.decode("utf-8", "replace")))
    _, status, ru = os.wait4(proc.pid, 0)
    wall = time.monotonic() - t0
    sampler.stop()
    os.close(master)
    err.close()
    rc = os.waitstatus_to_exitcode(status)
    mb = 1 / (1 << 20)
    timeline = []
    if timeline_every > 0:
        last = -1e9
        for t, rss, fp, _n in sampler.samples:
            if t - last >= timeline_every:
                timeline.append((round(t, 2), round(rss * mb, 1), round(fp * mb, 1)))
                last = t
    return RunResult(cmd, rc, wall, ru.ru_utime + ru.ru_stime, lines, stderr_path, sampler.summary(), timeline)


# ---------------------------------------------------------------- 統計

def stats(values: list[float]) -> dict:
    v = [x for x in values if x is not None]
    if not v:
        return {"median": None, "min": None, "max": None, "n": 0}
    return {"median": round(statistics.median(v), 4), "min": round(min(v), 4), "max": round(max(v), 4), "n": len(v),
            "values": [round(x, 4) for x in v]}


def percentiles(values: list[float], ps=(50, 95, 99)) -> dict:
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


def fmt_stat(s: dict | None, digits: int = 1) -> str:
    """中央値（min–max）."""
    if not s or s.get("median") is None:
        return "—"
    if s.get("n", 0) <= 1:
        return f"{s['median']:.{digits}f}"
    return f"{s['median']:.{digits}f} ({s['min']:.{digits}f}–{s['max']:.{digits}f})"


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    tmp.replace(path)
