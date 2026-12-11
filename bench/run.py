"""MotionLandmarker の内部挙動の測定ハーネス（使い方は bench/README.md）.

  uv run --project bench python bench/run.py <コマンド> [--repo <リポジトリ / worktree>] [--label <名前>] ...

コマンド：
  prepare   クリップを確かめ，サイドカーのコピーを <repo> のソースで更新し，Swift 版を Release でビルドする
  import    動画の処理（Python 版 / Swift 版）× クリップ × 1 人 / 複数人 × 深度 on / off を N 回．時間・fps・メモリ・出力の照合
  stages    段階別の内訳（Python 版：関数の包みで壁時計．Swift 版：サイドカーの要求ごとの時刻と sample）
  latency   ライブ相当の遅延（Python 版の Pipeline.process，サイドカーの要求→応答）
  startup   起動時間（Python 版のパイプライン，サイドカー）
  longmem   長時間のメモリ（far5_full を複数人＋深度で両版）
  all       上の全部（prepare → import → stages → latency → startup → longmem）
  report    results/<label>/ の JSON から表（summary.md）を作り直す．--base で別のラベルと比べる
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import benchlib as B  # noqa: E402
import compare as C   # noqa: E402

CLIPS = ["live", "listen2", "far5"]
IMPLS = ["py", "swift"]


# ---------------------------------------------------------------- 対象（リポジトリ / worktree）

def main_worktree(repo: Path) -> Path:
    out = subprocess.run(["git", "-C", str(repo), "worktree", "list", "--porcelain"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith("worktree "):
            return Path(line.split(" ", 1)[1])
    return repo


def repo_key(repo: Path) -> str:
    return "main" if repo.resolve() == main_worktree(repo).resolve() else re.sub(r"[^A-Za-z0-9_.-]", "_", repo.name)


def app_path(repo: Path) -> Path:
    return B.data_root() / "dd" / repo_key(repo) / "Build/Products/Release/MotionLandmarker.app/Contents/MacOS/MotionLandmarker"


def clean_env(**extra) -> dict:
    """子プロセスの環境（ハーネスの uv run が付けた VIRTUAL_ENV は渡さない）."""
    env = dict(os.environ)
    env.pop("VIRTUAL_ENV", None)
    env.update(extra)
    return env


def py_env(repo: Path) -> tuple[Path, dict]:
    """Python 版を動かす cwd と環境．worktree に python/.venv が無ければ本体の python/.venv を使い，
    PYTHONPATH で <repo>/python のソースを読ませる（読み込んだ場所は毎回確かめる）."""
    cwd = repo / "python"
    env = clean_env()
    if not (cwd / ".venv").is_dir():
        env["UV_PROJECT_ENVIRONMENT"] = str(main_worktree(repo) / "python" / ".venv")
    env["PYTHONPATH"] = str(cwd)
    env.pop("VIRTUAL_ENV", None)
    return cwd, env


def py_cmd(*args) -> list[str]:
    return [B.UV, "run", "--no-sync", "python", *args]


def check_py_package(repo: Path) -> str:
    cwd, env = py_env(repo)
    out = subprocess.run(py_cmd("-c", "import motionlandmarker,sys;print(motionlandmarker.__file__)"), cwd=cwd, env=env,
                         capture_output=True, text=True)
    path = out.stdout.strip()
    if not path or not Path(path).resolve().is_relative_to((repo / "python").resolve()):
        raise SystemExit(f"Python 版が {repo}/python から読み込まれていません: {path!r} {out.stderr[-500:]}")
    return path


def sidecar_dir(repo: Path) -> Path:
    """サイドカーのコピー．本体は <データ>/sidecar，worktree は <データ>/sidecar-<名前>（A/B で両方を同じ回に使うため）."""
    key = repo_key(repo)
    return B.sidecar_dir() if key == "main" else B.data_root() / f"sidecar-{key}"


def sidecar_python(repo: Path) -> Path:
    return sidecar_dir(repo) / ".venv" / "bin" / "python"


# ---------------------------------------------------------------- prepare

def verify_clips() -> dict:
    r = subprocess.run([str(B.BENCH_DIR / "make_clips.sh"), str(B.clips_dir())], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("クリップが基準と違います（bench/make_clips.sh）:\n" + r.stdout + r.stderr)
    manifest = (B.clips_dir() / "manifest.txt").read_text()
    return {line.split("|")[1]: line.split("|")[2] for line in manifest.splitlines() if line.startswith("sha256|")}


def sync_sidecar(repo: Path) -> dict:
    """<repo>/landmarker の .py・pyproject.toml・uv.lock・models をサイドカーのコピーへ（.venv は触らない）．
    依存関係が変わったときだけ uv sync（--extra depth）．models は gitignore なので worktree に無ければ本体のものを使う."""
    src = repo / "landmarker"
    dst = sidecar_dir(repo)
    dst.mkdir(parents=True, exist_ok=True)
    state_path = dst / ".bench_source.json"
    old = json.loads(state_path.read_text()) if state_path.exists() else {}
    files = {}
    for p in sorted(src.glob("*.py")) + [src / "pyproject.toml", src / "uv.lock"]:
        shutil.copy2(p, dst / p.name)
        files[p.name] = B.sha256(p)
    for p in sorted(dst.glob("*.py")):
        if p.name not in files:
            p.unlink()          # 元から消えたファイル
    models = src / "models" if (src / "models").is_dir() else main_worktree(repo) / "landmarker" / "models"
    (dst / "models").mkdir(exist_ok=True)
    for p in sorted(models.iterdir()):
        if p.is_file():
            if not (dst / "models" / p.name).exists() or B.sha256(p) != B.sha256(dst / "models" / p.name):
                shutil.copy2(p, dst / "models" / p.name)
            files["models/" + p.name] = B.sha256(p)
    shutil.rmtree(dst / "__pycache__", ignore_errors=True)
    synced = False
    if (old.get("files", {}).get("uv.lock") != files["uv.lock"]
            or old.get("files", {}).get("pyproject.toml") != files["pyproject.toml"] or not (dst / ".venv").is_dir()):
        subprocess.run([B.UV, "sync", "--project", str(dst), "--python", "3.12", "--extra", "depth"], check=True, env=clean_env())
        synced = True
    state = {"repo": B.git_info(repo), "files": files, "uv_synced": synced, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    B.write_json(state_path, state)
    return state


def build_swift(repo: Path, log_dir: Path) -> dict:
    dd = B.data_root() / "dd" / repo_key(repo)
    log = log_dir / f"build_release_{repo_key(repo)}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = clean_env(DEVELOPER_DIR="/Applications/Xcode.app/Contents/Developer")
    t = time.monotonic()
    with open(log, "w") as f:
        r = subprocess.run(["xcodebuild", "-project", "MotionLandmarker.xcodeproj", "-scheme", "MotionLandmarker",
                            "-configuration", "Release", "-derivedDataPath", str(dd), "clean", "build",
                            "CODE_SIGNING_ALLOWED=NO"],
                           cwd=repo, env=env, stdout=f, stderr=subprocess.STDOUT)
    text = log.read_text(errors="replace")
    if r.returncode != 0:
        raise SystemExit(f"Swift 版のビルドに失敗しました（{log}）")
    return {"app": str(app_path(repo)), "build_s": round(time.monotonic() - t, 1),
            "warning_lines": sum(1 for line in text.splitlines() if "warning:" in line),
            "warnings_unique": len({line for line in text.splitlines() if line.startswith("/") and "warning:" in line}),
            "log": str(log)}


def cmd_prepare(a) -> dict:
    res_dir = B.results_dir(a.label)
    clips = verify_clips()
    side = sync_sidecar(a.repo)
    build = build_swift(a.repo, res_dir / "logs") if not a.no_build else {"app": str(app_path(a.repo)), "skipped": True}
    pkg = check_py_package(a.repo)
    info = {"repo": B.git_info(a.repo), "clips_sha256": clips, "sidecar": side, "swift_build": build, "py_package": pkg}
    B.write_json(res_dir / "prepare.json", info)
    print(json.dumps({"build": build, "py_package": pkg, "uv_synced": side["uv_synced"]}, ensure_ascii=False, indent=1))
    return info


# ---------------------------------------------------------------- import（速度・メモリ・出力の照合）

def case_name(clip: str, mode: int, depth: int) -> str:
    return f"{clip}_m{mode}_d{depth}"


def import_command(impl: str, repo: Path, clip: Path, out: Path, mode: int, depth: int,
                   extra_env: dict | None = None, cancel_after: int | None = None) -> tuple[list[str], dict, Path]:
    if impl == "py" and cancel_after is not None:
        # 途中で中止（bench/py_cancel.py．import_video の is_cancelled）
        cwd, env = py_env(repo)
        cmd = py_cmd(str(B.BENCH_DIR / "py_cancel.py"), str(repo / "python"), str(clip), str(out),
                     "--after", str(cancel_after)) + (["--multi"] if mode == 2 else []) + (["--depth"] if depth else [])
    elif impl == "py":
        cwd, env = py_env(repo)
        cmd = py_cmd("-m", "motionlandmarker", "import", str(clip), str(out))
        if mode == 2:
            cmd.append("--multi")
        if depth:
            cmd.append("--depth")
    else:
        cwd = B.data_root()
        env = clean_env()
        env["ML_PERSON_MODE"] = str(mode)
        env["ML_IMPORT_DEPTH"] = str(depth)
        cmd = [str(app_path(repo)), "--import", str(clip), str(sidecar_dir(repo)), str(out)]
    env.update(extra_env or {})
    return cmd, env, cwd


def parse_imported(lines: list[tuple[float, str]]) -> dict:
    info = {}
    for _, s in lines:
        if s.startswith("imported "):
            for k, v in re.findall(r"(\w+)=(\S+)", s):
                info[k] = v
        m = re.match(r"mode -> (\d+)( error=(.*))?", s)
        if m and m.group(3):
            info["mode_error"] = m.group(3)
        if s.startswith("import failed") or s.startswith("sidecar "):
            info["failure"] = s
    return info


def validate(impl: str, rr: B.RunResult, info: dict, allow_skipped: bool = False) -> str | None:
    if rr.returncode != 0:
        return f"終了コード {rr.returncode}: {info.get('failure', '')}"
    if "frames" not in info:
        return "imported の行がありません"
    if int(info["frames"]) <= 0:
        return "フレーム数が 0"
    if int(info.get("skipped", 0)) != 0 and not allow_skipped:
        return f"skipped={info['skipped']}"
    if info.get("depth_note"):
        return f"depth_note={info['depth_note']}"
    if info.get("mode_error"):
        return f"mode error={info['mode_error']}"
    return None


def run_import_once(impl: str, repo: Path, clip: str, mode: int, depth: int, out: Path, log_dir: Path,
                    tag: str, timeline_every: float = 0.0, extra_env: dict | None = None,
                    on_line=None, clip_path: Path | None = None, cancel_after: int | None = None,
                    allow_skipped: bool = False) -> tuple[B.RunResult, dict, str | None]:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cmd, env, cwd = import_command(impl, repo, clip_path or B.clips_dir() / f"{clip}.mp4", out, mode, depth, extra_env,
                                   cancel_after)
    log_dir.mkdir(parents=True, exist_ok=True)
    rr = B.run_tree(cmd, env=env, cwd=cwd, stderr_path=log_dir / f"{tag}.stderr.log",
                    timeline_every=timeline_every, on_line=on_line,
                    sample_interval=0.2 if timeline_every == 0 else min(0.5, timeline_every))
    (log_dir / f"{tag}.stdout.log").write_text("\n".join(f"{t:9.3f} {s}" for t, s in rr.lines))
    info = parse_imported(rr.lines)
    return rr, info, validate(impl, rr, info, allow_skipped)


def run_metrics(rr: B.RunResult, info: dict) -> dict:
    frames = int(info.get("frames", 0) or 0)
    return {"wall_s": round(rr.wall_s, 3), "frames": frames,
            "fps_overall": round(frames / rr.wall_s, 3) if rr.wall_s else None,
            "fps_steady": round(rr.steady_fps(), 3) if rr.steady_fps() else None,
            "first_progress_s": round(rr.first_progress_s(), 3) if rr.first_progress_s() else None,
            "cpu_s": round(rr.cpu_s, 2), **rr.memory}


def drop_videos(out: Path):
    for p in out.rglob("*.mp4"):
        p.unlink()


def cmd_import(a) -> dict:
    res_dir = B.results_dir(a.label)
    log_dir = res_dir / "logs" / "import"
    runs_root = B.data_root() / "runs" / a.label
    clips_sha = verify_clips()
    path_json = res_dir / "import.json"
    results = json.loads(path_json.read_text()) if path_json.exists() and not a.fresh else {"cases": {}}
    results["repo"] = B.git_info(a.repo)
    results["settings"] = {"reps": a.reps, "warmup": a.warmup, "save_ref": a.save_ref}
    if "py" in a.impls:
        results["py_package"] = check_py_package(a.repo)
    t_all = time.monotonic()
    for impl in a.impls:
        for clip in a.clips:
            for mode in a.modes:
                for depth in a.depths:
                    case = case_name(clip, mode, depth)
                    key = f"{impl}/{case}"
                    ref = B.ref_dir() / impl / case
                    manifest = C.load_manifest(ref)
                    if not a.save_ref and manifest is None:
                        print(f"!! {key}: 基準がありません（--save-ref で HEAD の出力を基準にする）", flush=True)
                    runs, comparisons, errors = [], [], []
                    total = a.warmup + a.reps
                    for i in range(total):
                        warm = i < a.warmup
                        tag = f"{impl}_{case}_{'warm' if warm else 'rep'}{i - a.warmup + 1 if not warm else i + 1}"
                        pre = B.preflight(key)
                        out = runs_root / impl / case / tag
                        rr, info, err = run_import_once(impl, a.repo, clip, mode, depth, out, log_dir, tag)
                        m = run_metrics(rr, info)
                        m["preflight"] = pre
                        m["tag"] = tag
                        if err:
                            errors.append(f"{tag}: {err}")
                            print(f"!! {key} {tag}: {err}", flush=True)
                            m["error"] = err
                        else:
                            if a.save_ref and i == 0:
                                C.save_ref(out, ref, {"repo": B.git_info(a.repo), "clip_sha256": clips_sha.get(clip),
                                                      "case": case, "impl": impl, "tag": tag,
                                                      "time": time.strftime("%Y-%m-%d %H:%M:%S")})
                                manifest = C.load_manifest(ref)
                                m["compare"] = {"status": "reference"}
                            elif manifest is not None:
                                cr = C.compare_dirs(ref, out, manifest)
                                if a.save_ref or a.add_ref_rep:
                                    # 基準を作る測定の反復：違ったファイル・動画を非決定的として記録し，記録した後の基準で判定し直す
                                    C.update_noise(ref, cr)
                                    manifest = C.load_manifest(ref)
                                    cr = C.compare_dirs(ref, out, manifest)
                                    cr["ref_rep"] = True
                                m["compare"] = cr
                                comparisons.append(cr["status"])
                        drop_videos(out)
                        if not warm:
                            runs.append(m)
                        print(f"   {key:22s} {tag:28s} wall {m['wall_s']:7.2f}s  steady {m['fps_steady'] or 0:6.2f} fps  "
                              f"rss {m.get('peak_rss_mb') or 0:7.0f} MB  fp {m.get('peak_footprint_mb') or 0:7.0f} MB  "
                              f"{(m.get('compare') or {}).get('status', '')}", flush=True)
                    ok_runs = [r for r in runs if "error" not in r]
                    summary = {k: B.stats([r[k] for r in ok_runs if r.get(k) is not None])
                               for k in ("wall_s", "fps_overall", "fps_steady", "first_progress_s", "cpu_s",
                                         "peak_rss_mb", "peak_footprint_mb")}
                    results["cases"][key] = {"impl": impl, "clip": clip, "mode": mode, "depth": depth,
                                             "frames": ok_runs[0]["frames"] if ok_runs else None,
                                             "summary": summary, "runs": runs, "errors": errors,
                                             "compare": comparisons}
                    B.write_json(path_json, results)
    results["elapsed_s"] = round(time.monotonic() - t_all, 1)
    B.write_json(path_json, results)
    if a.save_ref:
        results["nondeterminism"] = collect_nondeterminism()
        B.write_json(path_json, results)
    write_summary(a.label, a.base)
    return results


def collect_nondeterminism() -> dict:
    """基準の manifest から，反復でバイトが変わったファイルと差の場所をまとめる."""
    out = {}
    root = B.ref_dir()
    for mpath in sorted(root.glob("*/*/manifest.json")):
        man = json.loads(mpath.read_text())
        key = f"{mpath.parent.parent.name}/{mpath.parent.name}"
        nd = {rel: {"noise_max_abs": f.get("noise_max_abs"), "where": f.get("noise_where"),
                    "structure": f.get("noise_structure")}
              for rel, f in man["files"].items() if not f.get("deterministic", True)}
        for rel, v in (man.get("videos") or {}).items():
            if not v.get("bytes_deterministic", True):
                nd[rel] = {"video": True, "bytes_deterministic": False,
                           "pixels_deterministic": v.get("pixels_deterministic", True),
                           "noise_min_psnr": v.get("noise_min_psnr")}
        out[key] = nd
    return out


# ---------------------------------------------------------------- stages（段階別の内訳）

STAGE_CASES = [("live", 1, 0), ("live", 1, 1), ("listen2", 2, 0), ("listen2", 2, 1)]

SAMPLE_CATEGORIES = [
    ("wait for sidecar (semaphore)", re.compile(r"semaphore_timedwait|OS_dispatch_semaphore\.wait|_dispatch_semaphore_wait")),
    ("InferenceImage (YCbCr→RGB, resize, BMP)", re.compile(r"InferenceImage\.")),
    ("AVAssetReader copyNextSampleBuffer (decode)", re.compile(r"copyNextSampleBuffer")),
    ("LandmarkRecorder.append (draw + encode)", re.compile(r"LandmarkRecorder\.append")),
    ("SkeletonRenderer / PersonTiles (draw)", re.compile(r"SkeletonRenderer\.|PersonTiles\.")),
    ("JSON parse (LandmarkFrame)", re.compile(r"JSONSerialization|LandmarkFrame|JSONDecoder")),
    ("pipe write (send to sidecar)", re.compile(r"LandmarkerClient\.send|FileHandle.*write")),
    ("MotionMetrics / PoseNormalizer", re.compile(r"MotionMetrics|PoseNormalizer")),
]
IDLE = re.compile(r"__psynch_cvwait|__workq_kernreturn|semaphore_timedwait_trap|semaphore_wait_trap|mach_msg2_trap|"
                  r"kevent|__select|__semwait_signal|start_wqthread|__ulock_wait|read  \(in libsystem_kernel")


def parse_sample(path: Path) -> dict:
    """macOS の sample の出力から，スレッドごとの標本数と分類ごとの（入れ子の外側の）標本数，CPU を使っていた上位の関数."""
    text = path.read_text(errors="replace")
    threads = []
    cur = None
    node_re = re.compile(r"^(\s*)(?:[+!:| ]\s*)*(\d+) (.*)$")
    in_graph = False
    for line in text.splitlines():
        if line.startswith("Call graph:"):
            in_graph = True
            continue
        if line.startswith("Total number in stack") or line.startswith("Sort by top of stack"):
            in_graph = False
        if not in_graph:
            continue
        m = re.match(r"^    (\d+) (Thread_\S+.*)$", line)
        if m:
            cur = {"name": m.group(2).strip()[:90], "samples": int(m.group(1)), "nodes": []}
            threads.append(cur)
            continue
        if cur is None:
            continue
        m = re.match(r"^\s*[+!:| ]+\s*(\d+) (.*)$", line)
        if m:
            indent = len(line) - len(line.lstrip(" +!:|"))
            cur["nodes"].append((indent, int(m.group(1)), m.group(2)))
    out_threads = []
    for th in threads:
        cats = {}
        for label, rx in SAMPLE_CATEGORIES:
            total, stack_indent = 0, None
            for indent, count, name in th["nodes"]:
                if stack_indent is not None and indent > stack_indent:
                    continue        # 数えた節の内側
                stack_indent = None
                if rx.search(name):
                    total += count
                    stack_indent = indent
            if total:
                cats[label] = total
        if cats or th["samples"] > 0:
            out_threads.append({"thread": th["name"], "samples": th["samples"], "categories": cats})
    top = []
    m = re.search(r"Sort by top of stack.*?\n(.*?)\n\n", text, re.S)
    if m:
        for line in m.group(1).splitlines():
            mm = re.match(r"^\s+(.*?)\s+(\d+)$", line)
            if mm and not IDLE.search(mm.group(1)):
                top.append((mm.group(1).strip()[:100], int(mm.group(2))))
    # 待ちだけのスレッド（CoreMedia の作業スレッドなど）は出さない
    wait = SAMPLE_CATEGORIES[0][0]
    interesting = [t for t in out_threads if set(t["categories"]) - {wait}]
    return {"threads_with_categories": interesting, "top_of_stack_busy": top[:20]}


def analyze_trace(path: Path) -> dict:
    """サイドカーの要求ごとの時刻（hook/sitecustomize.py）→ サイドカーの処理時間と Swift 側の時間."""
    recs, ev = [], {}
    for line in path.read_text().splitlines():
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "ev" in o:
            ev[o["ev"]] = o["t"]
        elif o.get("k") == "frame" and o.get("tx") and o.get("rx"):
            recs.append(o)
    if len(recs) < 3:
        return {"frames": len(recs)}
    proc = [(r["tx"] - r["rx"]) * 1000 for r in recs]                     # 受け取り終えてから応答まで（復号・検出・深度）
    recv = [(r["rx"] - r["hdr"]) * 1000 for r in recs]                     # ヘッダから画像を受け取り終えるまで（パイプ）
    gap = [(b["hdr"] - a["tx"]) * 1000 for a, b in zip(recs, recs[1:])]  # 応答を書いてから次の要求のヘッダまで（Swift 側）
    period = [(b["hdr"] - a["hdr"]) * 1000 for a, b in zip(recs, recs[1:])]
    depth = [r["depth_ms"] for r in recs if r.get("depth_ms")]
    span = recs[-1]["tx"] - recs[0]["hdr"]
    return {"frames": len(recs),
            "sidecar_start_to_ready_s": round(ev["ready"] - ev["start"], 3) if "ready" in ev and "start" in ev else None,
            "sidecar_process_ms": B.percentiles(proc), "pipe_receive_ms": B.percentiles(recv),
            "swift_side_gap_ms": B.percentiles(gap), "frame_period_ms": B.percentiles(period),
            "depth_ms_reported": B.percentiles(depth) if depth else None,
            "share_sidecar_process_pct": round(100 * sum(proc) / 1000 / span, 1),
            "share_pipe_receive_pct": round(100 * sum(recv) / 1000 / span, 1),
            "share_swift_gap_pct": round(100 * sum(gap) / 1000 / span, 1),
            "payload_kb": round(sum(r["len"] for r in recs) / len(recs) / 1024, 1)}


def cmd_stages(a) -> dict:
    res_dir = B.results_dir(a.label)
    log_dir = res_dir / "logs" / "stages"
    log_dir.mkdir(parents=True, exist_ok=True)
    runs_root = B.data_root() / "runs" / a.label / "stages"
    prev = _load(a.label, "stages") or {}
    out = {"repo": B.git_info(a.repo), "py": prev.get("py", {}), "swift": prev.get("swift", {})}
    cases = [c for c in STAGE_CASES if c[0] in a.clips and c[1] in a.modes and c[2] in a.depths]
    if "py" in a.impls:
        cwd, env = py_env(a.repo)
        for clip, mode, depth in cases:
            name = case_name(clip, mode, depth)
            B.preflight(f"stages py/{name}")
            o = runs_root / "py" / name
            shutil.rmtree(o, ignore_errors=True)
            jpath = log_dir / f"py_{name}.json"
            cmd = py_cmd(str(B.BENCH_DIR / "py_stages.py"), str(a.repo / "python"), str(B.clips_dir() / f"{clip}.mp4"),
                         str(o), "--json", str(jpath)) + (["--multi"] if mode == 2 else []) + (["--depth"] if depth else [])
            with open(log_dir / f"py_{name}.stderr.log", "w") as err:
                subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.DEVNULL, stderr=err, check=True)
            out["py"][name] = json.loads(jpath.read_text())
            drop_videos(o)
            print(f"   stages py/{name}: {out['py'][name]['import_video_s']} s", flush=True)
            B.write_json(res_dir / "stages.json", out)
    if "swift" in a.impls:
        for clip, mode, depth in cases:
            name = case_name(clip, mode, depth)
            B.preflight(f"stages swift/{name}")
            trace = log_dir / f"swift_{name}.trace.jsonl"
            sample_file = log_dir / f"swift_{name}.sample.txt"
            sampled = {}

            def on_line(s, proc, sampled=sampled, sample_file=sample_file):
                # 処理が始まって（最初の進捗の行）から 5 秒間，アプリのプロセスを sample する（サイドカーは別プロセス）
                if not sampled and re.fullmatch(r"\d+/\d+", s.strip()):
                    sampled["p"] = subprocess.Popen(["sample", str(proc.pid), "5", "-mayDie", "-file", str(sample_file)],
                                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            o = runs_root / "swift" / name
            rr, info, err = run_import_once("swift", a.repo, clip, mode, depth, o, log_dir, f"swift_{name}",
                                            extra_env={"PYTHONPATH": str(B.BENCH_DIR / "hook"),
                                                       "ML_BENCH_TRACE": str(trace)}, on_line=on_line)
            if "p" in sampled:
                sampled["p"].wait(timeout=60)
            res = {"wall_s": round(rr.wall_s, 3), "error": err, "trace": analyze_trace(trace) if trace.exists() else None,
                   "sample": parse_sample(sample_file) if sample_file.exists() else None}
            out["swift"][name] = res
            drop_videos(o)
            print(f"   stages swift/{name}: wall {res['wall_s']} s, gap {((res['trace'] or {}).get('swift_side_gap_ms') or {}).get('p50')} ms",
                  flush=True)
            B.write_json(res_dir / "stages.json", out)
    write_summary(a.label, a.base)
    return out


# ---------------------------------------------------------------- latency / startup

# 複数人は far5_full（長いのでクリップの終わりから先頭へ戻る不連続を通らない．listen2 は 60 fps 5 秒しかない）
LATENCY_CASES = [("live", 1, 0), ("live", 1, 1), ("far5_full", 2, 0), ("far5_full", 2, 1)]
# 複数人は 1 フレームが遅いので，標本数（200 前後）を確保するために長く流す
MULTI_LIVE_SECONDS = 30


def cmd_latency(a) -> dict:
    res_dir = B.results_dir(a.label)
    log_dir = res_dir / "logs" / "latency"
    log_dir.mkdir(parents=True, exist_ok=True)
    prev = _load(a.label, "latency") or {}
    out = {"repo": B.git_info(a.repo), "py": prev.get("py", {}), "sidecar": prev.get("sidecar", {})}
    clips = a.clips + (["far5_full"] if "far5" in a.clips or "listen2" in a.clips else [])
    cases = [c for c in LATENCY_CASES if c[0] in clips and c[1] in a.modes and c[2] in a.depths]
    for clip, mode, depth in cases:
        name = case_name(clip, mode, depth)
        flags = (["--multi"] if mode == 2 else []) + (["--depth"] if depth else [])
        if "py" in a.impls:
            B.preflight(f"latency py/{name}")
            cwd, env = py_env(a.repo)
            jpath = log_dir / f"py_{name}.json"
            with open(log_dir / f"py_{name}.stderr.log", "w") as err:
                subprocess.run(py_cmd(str(B.BENCH_DIR / "py_live.py"), "latency", str(a.repo / "python"),
                                      str(B.clips_dir() / f"{clip}.mp4"), "--seconds", str(MULTI_LIVE_SECONDS if mode == 2 else a.live_seconds),
                                      "--json", str(jpath), *flags),
                               cwd=cwd, env=env, stdout=subprocess.DEVNULL, stderr=err, check=True)
            out["py"][name] = json.loads(jpath.read_text())
            print(f"   latency py/{name}: {out['py'][name]['process_ms']}", flush=True)
        if "swift" in a.impls:
            for style in ("live", "import"):
                B.preflight(f"latency sidecar/{name}/{style}")
                jpath = log_dir / f"sidecar_{name}_{style}.json"
                subprocess.run([str(sidecar_python(a.repo)), "-I", str(B.BENCH_DIR / "sidecar_probe.py"), "requests",
                                str(sidecar_dir(a.repo)), str(B.clips_dir() / f"{clip}.mp4"), "--style", style,
                                "--frames", str(a.probe_frames), "--stderr", str(log_dir / f"sidecar_{name}_{style}.stderr.log"),
                                "--json", str(jpath), *flags], cwd=B.data_root(), env=clean_env(), stdout=subprocess.DEVNULL, check=True)
                out["sidecar"][f"{name}/{style}"] = json.loads(jpath.read_text())
                print(f"   latency sidecar/{name}/{style}: {out['sidecar'][f'{name}/{style}']['rtt_ms']}", flush=True)
        B.write_json(res_dir / "latency.json", out)
    write_summary(a.label, a.base)
    return out


def cmd_startup(a) -> dict:
    res_dir = B.results_dir(a.label)
    log_dir = res_dir / "logs" / "startup"
    log_dir.mkdir(parents=True, exist_ok=True)
    prev = _load(a.label, "startup") or {}
    out = {"repo": B.git_info(a.repo), "py": prev.get("py", {}), "sidecar": prev.get("sidecar", {})}
    for mode in a.modes:
        for depth in a.depths:
            name = f"m{mode}_d{depth}"
            flags = (["--multi"] if mode == 2 else []) + (["--depth"] if depth else [])
            clip = str(B.clips_dir() / ("live.mp4" if mode == 1 else "listen2.mp4"))
            if "py" in a.impls:
                reps = []
                for i in range(a.reps):
                    B.preflight(f"startup py/{name}")
                    cwd, env = py_env(a.repo)
                    jpath = log_dir / f"py_{name}_{i + 1}.json"
                    env["ML_BENCH_T0"] = repr(time.time())
                    with open(log_dir / f"py_{name}_{i + 1}.stderr.log", "w") as err:
                        subprocess.run(py_cmd(str(B.BENCH_DIR / "py_live.py"), "startup", str(a.repo / "python"), clip,
                                              "--json", str(jpath), *flags),
                                       cwd=cwd, env=env, stdout=subprocess.DEVNULL, stderr=err, check=True)
                    reps.append(json.loads(jpath.read_text()))
                out["py"][name] = {"runs": reps, "summary": {k: B.stats([r[k] for r in reps if isinstance(r.get(k), (int, float))])
                                                             for k in reps[0] if isinstance(reps[0][k], (int, float)) and not isinstance(reps[0][k], bool)}}
                print(f"   startup py/{name}: {out['py'][name]['summary'].get('spawn_to_first_result_s')}", flush=True)
            if "swift" in a.impls:
                reps = []
                for i in range(a.reps):
                    B.preflight(f"startup sidecar/{name}")
                    jpath = log_dir / f"sidecar_{name}_{i + 1}.json"
                    subprocess.run([str(sidecar_python(a.repo)), "-I", str(B.BENCH_DIR / "sidecar_probe.py"), "startup",
                                    str(sidecar_dir(a.repo)), clip, "--stderr", str(log_dir / f"sidecar_{name}_{i + 1}.stderr.log"),
                                    "--json", str(jpath), *flags], cwd=B.data_root(), env=clean_env(), stdout=subprocess.DEVNULL, check=True)
                    reps.append(json.loads(jpath.read_text()))
                out["sidecar"][name] = {"runs": reps, "summary": {k: B.stats([r[k] for r in reps if isinstance(r.get(k), (int, float))])
                                                                  for k in reps[0] if isinstance(reps[0][k], (int, float)) and not isinstance(reps[0][k], bool)}}
                print(f"   startup sidecar/{name}: {out['sidecar'][name]['summary'].get('spawn_to_ready_s')}", flush=True)
            B.write_json(res_dir / "startup.json", out)
    write_summary(a.label, a.base)
    return out


# ---------------------------------------------------------------- longmem

def slope_mb_per_min(timeline: list, start_frac: float = 0.5, col: int = 1, window: tuple | None = None) -> float | None:
    """timeline [(秒, rss_mb, footprint_mb)] の後半の一次の当てはめの傾き（MB/分）．window =（最初の進捗の秒，最後の進捗の秒）
    があればその区間（処理中．深度の重みの読み込みと終わりの書き出し・終了を除く）の後半を使う."""
    if len(timeline) < 6:
        return None
    t_begin, t_end = window if window else (0.0, timeline[-1][0])
    t_from = t_begin + (t_end - t_begin) * start_frac
    xs = [p[0] for p in timeline if t_from <= p[0] <= t_end]
    ys = [p[col] for p in timeline if t_from <= p[0] <= t_end]
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    return round(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx * 60, 2)


def cmd_longmem(a) -> dict:
    res_dir = B.results_dir(a.label)
    log_dir = res_dir / "logs" / "longmem"
    out_path = res_dir / "longmem.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    out["repo"] = B.git_info(a.repo)
    for impl in a.impls:
        B.preflight(f"longmem {impl}")
        o = B.data_root() / "runs" / a.label / "longmem" / impl
        rr, info, err = run_import_once(impl, a.repo, "far5_full", 2, 1, o, log_dir, f"{impl}_far5_full_m2_d1",
                                        timeline_every=1.0)
        prog = rr.progress()
        frames_at = [(round(t, 1), d) for t, d, _ in prog]
        window = (prog[0][0], prog[-1][0]) if len(prog) >= 2 else None
        res = {**run_metrics(rr, info), "error": err,
               "rss_slope_second_half_mb_per_min": slope_mb_per_min(rr.timeline, 0.5, 1, window),
               "footprint_slope_second_half_mb_per_min": slope_mb_per_min(rr.timeline, 0.5, 2, window),
               "timeline": rr.timeline, "progress": frames_at}
        # 出力の照合（基準があれば）
        ref = B.ref_dir() / impl / "far5_full_m2_d1"
        if a.save_ref and not err:
            C.save_ref(o, ref, {"repo": B.git_info(a.repo), "case": "far5_full_m2_d1", "impl": impl})
            res["compare"] = {"status": "reference"}
        elif C.load_manifest(ref) is not None and not err:
            res["compare"] = C.compare_dirs(ref, o, C.load_manifest(ref))
            if a.add_ref_rep:
                C.update_noise(ref, res["compare"])
                res["compare_before_noise_update"] = res["compare"]["status"]
                res["compare"] = C.compare_dirs(ref, o, C.load_manifest(ref))
        drop_videos(o)
        out[impl] = res
        print(f"   longmem {impl}: wall {res['wall_s']} s, peak rss {res.get('peak_rss_mb')} MB, "
              f"slope {res['rss_slope_second_half_mb_per_min']} MB/min, {err or ''}", flush=True)
        B.write_json(out_path, out)
    write_summary(a.label, a.base)
    return out



# ---------------------------------------------------------------- special（特殊な動画の照合セット）

# (名前, ファイル, 人数, 深度, 版, 中止するフレーム数)．ファイルは bench/make_special.sh の出力
SPECIAL_CASES = [
    ("rot90", "rot90.mp4", 1, 0, IMPLS, None),
    ("rot180", "rot180.mp4", 1, 0, IMPLS, None),
    ("rot270", "rot270.mp4", 1, 0, IMPLS, None),
    ("odd_mjpeg_641x361", "odd_mjpeg_641x361.mov", 1, 0, IMPLS, None),
    ("odd_h264_444_641x361", "odd_h264_444_641x361.mp4", 1, 0, IMPLS, None),
    ("odd_prores_639x359", "odd_prores_639x359.mov", 1, 0, IMPLS, None),
    ("narrow_478x270", "narrow_478x270.mp4", 1, 0, IMPLS, None),
    ("narrow_478x270", "narrow_478x270.mp4", 1, 1, IMPLS, None),
    ("bt709_tagged", "bt709_tagged.mp4", 1, 0, IMPLS, None),
    ("hevc", "hevc.mp4", 1, 0, IMPLS, None),
    ("empty_start", "empty_start.mov", 1, 0, IMPLS, None),
    ("empty_start", "empty_start.mov", 1, 1, IMPLS, None),
    ("empty_start", "empty_start.mov", 2, 0, IMPLS, None),
    ("empty_mid", "empty_mid.mov", 1, 0, IMPLS, None),
    # 処理の中止（Python 版だけ．Swift 版の --import には中止の経路が無い）
    ("cancel_live", "../clips/live.mp4", 1, 0, ["py"], 100),
]


def verify_special() -> None:
    r = subprocess.run([str(B.BENCH_DIR / "make_special.sh"), str(B.data_root() / "special")], capture_output=True, text=True,
                       env=clean_env())
    if r.returncode != 0:
        raise SystemExit("特殊な動画が基準と違います（bench/make_special.sh）:\n" + r.stdout + r.stderr)


def cmd_special(a) -> dict:
    """特殊な動画の import を両版で 1 回ずつ（--reps）流し，基準（ref/<版>/special_*）と照合する."""
    verify_clips()
    verify_special()
    res_dir = B.results_dir(a.label)
    log_dir = res_dir / "logs" / "special"
    path_json = res_dir / "special.json"
    results = json.loads(path_json.read_text()) if path_json.exists() else {"cases": {}}
    results["repo"] = B.git_info(a.repo)
    for name, fname, mode, depth, impls, cancel in SPECIAL_CASES:
        for impl in impls:
            if impl not in a.impls:
                continue
            case = f"special_{name}_m{mode}_d{depth}"
            key = f"{impl}/{case}"
            ref = B.ref_dir() / impl / case
            runs = []
            for i in range(a.special_reps):
                B.preflight(key, allow_others=True)    # 時間は測らない（出力の照合だけ）
                tag = f"{impl}_{case}_{i + 1}"
                out = B.data_root() / "runs" / a.label / "special" / impl / case
                rr, info, err = run_import_once(impl, a.repo, name, mode, depth, out, log_dir, tag,
                                                clip_path=B.data_root() / "special" / fname, cancel_after=cancel,
                                                allow_skipped=True)
                m = {"wall_s": round(rr.wall_s, 2), "frames": info.get("frames"), "skipped": info.get("skipped"),
                     "notes": {k: v for k, v in info.items() if k in ("depth_note", "track_note", "bgra_fallback")}}
                if err:
                    m["error"] = err
                elif a.save_ref and i == 0:
                    C.save_ref(out, ref, {"repo": B.git_info(a.repo), "case": case, "impl": impl, "file": fname,
                                          "time": time.strftime("%Y-%m-%d %H:%M:%S")})
                    m["compare"] = {"status": "reference"}
                elif C.load_manifest(ref) is not None:
                    cr = C.compare_dirs(ref, out, C.load_manifest(ref))
                    if a.save_ref or a.add_ref_rep:
                        C.update_noise(ref, cr)
                        cr = C.compare_dirs(ref, out, C.load_manifest(ref))
                        cr["ref_rep"] = True
                    m["compare"] = cr
                else:
                    m["compare"] = {"status": "no_reference"}
                drop_videos(out)
                runs.append(m)
                print(f"   {key:45s} frames {m['frames']} skipped {m['skipped']} {m.get('error') or (m.get('compare') or {}).get('status')}",
                      flush=True)
            results["cases"][key] = {"impl": impl, "name": name, "file": fname, "mode": mode, "depth": depth,
                                     "cancel_after": cancel, "runs": runs}
            B.write_json(path_json, results)
    write_summary(a.label, a.base)
    return results


# ---------------------------------------------------------------- ab（同じ回に基準と候補を交互に測る）

def cmd_ab(a) -> dict:
    """基準（--base）と候補（--cand）を，ケースごとに 基準→候補→基準→候補… と交互に --pairs 組測り，
    組ごとの比（候補 / 基準）の中央値と範囲を出す．候補（と基準）の出力は ref/ と照合する．
    --base と --cand が同じなら，比のノイズ幅（同じソースどうし）がわかる."""
    base, cand = a.base_repo.resolve(), a.cand_repo.resolve()
    res_dir = B.results_dir(a.label)
    log_dir = res_dir / "logs" / "ab"
    verify_clips()
    if not a.no_prepare:
        for repo in {base, cand}:
            sync_sidecar(repo)
            if "swift" in a.impls:
                build_swift(repo, res_dir / "logs")
            if "py" in a.impls:
                check_py_package(repo)
    path_json = res_dir / "ab.json"
    results = json.loads(path_json.read_text()) if path_json.exists() else {"cases": {}}
    results.update({"base": B.git_info(base), "cand": B.git_info(cand), "pairs": a.pairs,
                    "same_source": base == cand})
    for impl in a.impls:
        for clip in a.clips:
            for mode in a.modes:
                for depth in a.depths:
                    case = case_name(clip, mode, depth)
                    key = f"{impl}/{case}"
                    ref = B.ref_dir() / impl / case
                    manifest = C.load_manifest(ref)
                    rows = {"base": [], "cand": []}
                    order = []
                    for i in range(a.warmup):      # 捨てる（ディスクのキャッシュ・MPS の初回のコンパイル）
                        B.preflight(key)
                        run_import_once(impl, base, clip, mode, depth,
                                        B.data_root() / "runs" / a.label / "ab" / impl / case / "warm", log_dir,
                                        f"{impl}_{case}_warm{i + 1}")
                    for i in range(a.pairs):
                        for side, repo in (("base", base), ("cand", cand)):
                            B.preflight(key)
                            tag = f"{impl}_{case}_{side}{i + 1}"
                            out = B.data_root() / "runs" / a.label / "ab" / impl / case / tag
                            rr, info, err = run_import_once(impl, repo, clip, mode, depth, out, log_dir, tag)
                            m = run_metrics(rr, info)
                            m["tag"] = tag
                            if err:
                                m["error"] = err
                            elif manifest is not None:
                                m["compare"] = C.compare_dirs(ref, out, manifest)
                            drop_videos(out)
                            rows[side].append(m)
                            order.append(tag)
                            print(f"   {key:22s} {tag:30s} wall {m['wall_s']:7.2f}s  steady {m['fps_steady'] or 0:6.2f} fps  "
                                  f"fp {m.get('peak_footprint_mb') or 0:7.0f} MB  {(m.get('compare') or {}).get('status', m.get('error', ''))}",
                                  flush=True)

                    def ratios(k, rows=rows):
                        out = []
                        for b, c in zip(rows["base"], rows["cand"]):
                            if b.get(k) and c.get(k) and "error" not in b and "error" not in c:
                                out.append(c[k] / b[k])
                        return B.stats(out)
                    cstat = sorted({(r.get("compare") or {}).get("status", r.get("error", "—")) for r in rows["cand"]})
                    psnrs = [((r.get("compare") or {}).get("video") or {}).get("min_psnr") for r in rows["cand"]]
                    psnrs = [p for p in psnrs if p is not None]
                    results["cases"][key] = {
                        "impl": impl, "clip": clip, "mode": mode, "depth": depth, "order": order,
                        "ratio_fps_steady": ratios("fps_steady"), "ratio_wall": ratios("wall_s"),
                        "ratio_footprint": ratios("peak_footprint_mb"), "ratio_rss": ratios("peak_rss_mb"),
                        "base": {k: B.stats([r[k] for r in rows["base"] if r.get(k) is not None])
                                 for k in ("fps_steady", "wall_s", "peak_footprint_mb")},
                        "cand": {k: B.stats([r[k] for r in rows["cand"] if r.get(k) is not None])
                                 for k in ("fps_steady", "wall_s", "peak_footprint_mb")},
                        "cand_compare": cstat, "cand_video_min_psnr": min(psnrs) if psnrs else None, "runs": rows}
                    B.write_json(path_json, results)
    write_summary(a.label, None)
    return results

# ---------------------------------------------------------------- report

def _load(label: str, name: str) -> dict | None:
    p = B.data_root() / "results" / label / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def write_summary(label: str, base: str | None = None) -> Path:
    L = []
    imp = _load(label, "import")
    base_imp = _load(base, "import") if base else None
    prep = _load(label, "prepare")
    L.append(f"# 測定結果：{label}\n")
    if prep:
        r = prep["repo"]
        L.append(f"- 対象：{r['path']}（{r['branch']} {r['head'][:10]}{' dirty' if r['dirty'] else ''}）")
        b = prep.get("swift_build", {})
        if "warning_lines" in b:
            L.append(f"- Swift Release ビルド：warning を含む行 {b['warning_lines']}（一意 {b['warnings_unique']}），{b['build_s']} s")
    L.append("- 値は中央値（min–max），反復は import.json の settings．fps_steady は最初と最後の進捗の行の間（起動と書き出しの終わりを除く）")
    L.append("- CPU s は待った子プロセスの rusage．Swift 版はサイドカー（uv の子の python．SIGTERM で止める）の分が入らず，ほぼアプリだけ")
    L.append("- メモリはプロセスツリー全体（Swift はアプリ＋uv＋サイドカー，Python は uv＋python）の合計の最大．"
             "footprint は phys_footprint（MPS / Metal の割り当てを含む）\n")
    if imp:
        L.append("## 動画の処理（import）\n")
        hdr = "| 版 | クリップ | 人数 | 深度 | frames | 壁時計 s | fps（全体） | fps（定常） | CPU s | RSS MB | footprint MB | 出力 |"
        if base_imp:
            hdr += f" 壁時計 vs {base} |"
        L.append(hdr)
        L.append("|" + "---|" * (hdr.count("|") - 1))
        for key, c in imp["cases"].items():
            s = c["summary"]
            cmp_status = ",".join(sorted(set(c.get("compare") or []))) or ("—" if not c.get("errors") else "ERROR")
            row = (f"| {c['impl']} | {c['clip']} | {c['mode']} | {'on' if c['depth'] else 'off'} | {c.get('frames')} | "
                   f"{B.fmt_stat(s['wall_s'], 2)} | {B.fmt_stat(s['fps_overall'], 2)} | {B.fmt_stat(s['fps_steady'], 2)} | "
                   f"{B.fmt_stat(s['cpu_s'], 1)} | {B.fmt_stat(s['peak_rss_mb'], 0)} | {B.fmt_stat(s['peak_footprint_mb'], 0)} | {cmp_status} |")
            if base_imp:
                bc = base_imp["cases"].get(key)
                if bc and bc["summary"]["wall_s"].get("median") and s["wall_s"].get("median"):
                    ratio = s["wall_s"]["median"] / bc["summary"]["wall_s"]["median"]
                    row += f" {100 * (ratio - 1):+.1f}% |"
                else:
                    row += " — |"
            L.append(row)
            if c.get("errors"):
                L.append(f"|  | 失敗：{'; '.join(c['errors'])[:300]} |")
        L.append("")
        if imp.get("nondeterminism"):
            L.append("### 出力の非決定性（基準の反復で JSON / CSV のバイトが変わったファイル）\n")
            any_nd = False
            for key, files in imp["nondeterminism"].items():
                vids = {rel: f for rel, f in files.items() if f.get("video")}
                if vids:
                    pix = all(f["pixels_deterministic"] for f in vids.values())
                    L.append(f"- {key}: 動画 {len(vids)} 本のバイトが反復で変わる（基準の反復では画素は"
                             f"{'毎回同じ' if pix else '変わる'}．照合はフレーム数＋PSNR の最小 {C.SWIFT_VIDEO_MIN_PSNR:g} dB 以上）")
                for rel, f in files.items():
                    if f.get("video"):
                        continue
                    any_nd = True
                    where = ", ".join(f"{k} ≤ {v:.3g}" for k, v in list((f.get("where") or {}).items())[:4])
                    L.append(f"- {key}: `{rel}` 差の最大 {f['noise_max_abs']:.3g}（{where}）"
                             + (f" 構造：{f['structure']}" if f.get("structure") else ""))
            if not any_nd:
                L.append("- JSON / CSV：なし（全ケースで反復の間でバイト一致）")
            L.append("")
    sp = _load(label, "special")
    if sp:
        L.append("## 特殊な動画（special）\n")
        L.append("| 版 | ケース | 人数 | 深度 | frames | skipped | 出力（JSON / CSV / 動画） | 動画 |")
        L.append("|---|---|---|---|---|---|---|---|")
        for key, c in sp["cases"].items():
            for r in c["runs"]:
                cmp_ = r.get("compare") or {}
                vid = ",".join(sorted({v["verdict"] for v in ((cmp_.get("video") or {}).get("files") or {}).values()})) or "—"
                L.append(f"| {c['impl']} | {c['name']}{'（' + str(c['cancel_after']) + ' フレームで中止）' if c.get('cancel_after') else ''} | "
                         f"{c['mode']} | {'on' if c['depth'] else 'off'} | {r.get('frames')} | {r.get('skipped')} | "
                         f"{r.get('error') or cmp_.get('status', '—')} | {vid} |")
        L.append("")
    ab = _load(label, "ab")
    if ab:
        L.append(f"## A/B（基準 {ab['base']['path']} {ab['base']['head'][:10]} / 候補 {ab['cand']['path']} {ab['cand']['head'][:10]}，"
                 f"{ab['pairs']} 組を交互に{'．同じソースどうし（ノイズ幅）' if ab.get('same_source') else ''}）\n")
        L.append("| 版 | クリップ | 人数 | 深度 | 定常 fps の比 候補/基準 | 壁時計の比 | footprint の比 | 基準 fps | 候補 fps | 候補の照合 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for key, c in ab["cases"].items():
            L.append(f"| {c['impl']} | {c['clip']} | {c['mode']} | {'on' if c['depth'] else 'off'} | "
                     f"{B.fmt_stat(c['ratio_fps_steady'], 3)} | {B.fmt_stat(c['ratio_wall'], 3)} | {B.fmt_stat(c['ratio_footprint'], 3)} | "
                     f"{B.fmt_stat(c['base']['fps_steady'], 2)} | {B.fmt_stat(c['cand']['fps_steady'], 2)} | {','.join(c['cand_compare'])}"
                     + (f"（動画の PSNR 最小 {c['cand_video_min_psnr']:.1f} dB）" if c.get("cand_video_min_psnr") else "") + " |")
        L.append("")
    st = _load(label, "stages")
    if st:
        L.append("## 段階別の内訳\n")
        for name, r in st.get("py", {}).items():
            L.append(f"### Python import {name}（import_video {r['import_video_s']} s，{r['frames']} フレーム，"
                     f"初期化 {r['pipeline_init_s']} s）\n")
            L.append("| 段階 | s | % | ms/frame |")
            L.append("|---|---|---|---|")
            for sgl in r["stages"]:
                if sgl["pct"] >= 0.1:
                    L.append(f"| {sgl['stage']} | {sgl['s']:.2f} | {sgl['pct']:.1f} | {sgl['ms_per_frame']:.2f} |")
            L.append("")
        for name, r in st.get("swift", {}).items():
            tr = r.get("trace") or {}
            L.append(f"### Swift import {name}（壁時計 {r['wall_s']} s）\n")
            if tr.get("frames"):
                def p(x):
                    return f"{x['p50']:.1f} / {x['p95']:.1f}" if x else "—"
                L.append(f"- サイドカーの処理（画像を受け取り終えてから応答まで）p50/p95：{p(tr['sidecar_process_ms'])} ms"
                         f"（時間の {tr['share_sidecar_process_pct']}%）")
                L.append(f"- パイプで画像を受け取る（{tr['payload_kb']} KB）：{p(tr['pipe_receive_ms'])} ms（{tr['share_pipe_receive_pct']}%）")
                L.append(f"- Swift 側（応答を書いてから次の要求まで：結果の読み取り・描画・録画・次のフレームの読み出しと変換）："
                         f"{p(tr['swift_side_gap_ms'])} ms（{tr['share_swift_gap_pct']}%）")
                if tr.get("depth_ms_reported"):
                    L.append(f"- うち深度推定（サイドカーが応答に入れる ms）：{p(tr['depth_ms_reported'])} ms")
                L.append(f"- 1 フレームの周期：{p(tr['frame_period_ms'])} ms，サイドカーの起動から ready：{tr.get('sidecar_start_to_ready_s')} s")
            sm = r.get("sample")
            if sm:
                for th in sm["threads_with_categories"]:
                    cats = ", ".join(f"{k} {v}" for k, v in sorted(th["categories"].items(), key=lambda kv: -kv[1]))
                    L.append(f"- sample（5 s）{th['thread'][:60]}：全 {th['samples']} 標本中 {cats}")
                top = ", ".join(f"{n.split('  (in')[0][:40]} {c}" for n, c in sm["top_of_stack_busy"][:8])
                L.append(f"- sample の CPU を使っていた上位（全スレッド，待ちを除く）：{top}")
            L.append("")
    lat = _load(label, "latency")
    if lat:
        L.append("## ライブ相当の遅延（ms）\n")
        L.append("| 対象 | ケース | p50 | p95 | p99 | max | n | 達成 fps / 落としたフレーム |")
        L.append("|---|---|---|---|---|---|---|---|")
        for name, r in lat.get("py", {}).items():
            q = r["process_ms"]
            L.append(f"| Python Pipeline.process | {name} | {q['p50']} | {q['p95']} | {q['p99']} | {q['max']} | {q['n']} | "
                     f"{r['achieved_fps']} / {r['frames_dropped']} |")
        for name, r in lat.get("sidecar", {}).items():
            q = r["rtt_ms"]
            dm = r.get("depth_ms_reported")
            L.append(f"| サイドカー 要求→応答 | {name}（{r['payload_kb']} KB） | {q['p50']} | {q['p95']} | {q['p99']} | {q['max']} | {q['n']} | "
                     f"落とした {r['frames_dropped']}{'，深度 p50 ' + str(dm['p50']) if dm else ''} |")
        L.append("")
    su = _load(label, "startup")
    if su:
        L.append("## 起動時間（s）\n")
        for impl, title in (("py", "Python 版"), ("sidecar", "サイドカー")):
            for name, r in su.get(impl, {}).items():
                parts = ", ".join(f"{k} {B.fmt_stat(v, 3)}" for k, v in r["summary"].items())
                L.append(f"- {title} {name}：{parts}")
        L.append("")
    lm = _load(label, "longmem")
    if lm:
        L.append("## 長時間のメモリ（far5_full 2361 フレーム，複数人＋深度）\n")
        L.append("傾きは処理中（最初と最後の進捗の行の間）の後半の一次の当てはめ．人数の変化で段差があるので，範囲も見ること\n")
        L.append("| 版 | 壁時計 s | fps | RSS 最大 MB | footprint 最大 MB | 後半の傾き RSS MB/min | 後半の傾き footprint MB/min | 処理中の RSS 範囲 MB | 出力 |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for impl in IMPLS:
            r = lm.get(impl)
            if r:
                pr = r.get("progress") or []
                if len(pr) >= 2:
                    w = (pr[0][0], pr[-1][0])
                    r["rss_slope_second_half_mb_per_min"] = slope_mb_per_min(r["timeline"], 0.5, 1, w)
                    r["footprint_slope_second_half_mb_per_min"] = slope_mb_per_min(r["timeline"], 0.5, 2, w)
                    proc = [p for p in r["timeline"] if w[0] <= p[0] <= w[1]]
                    r["rss_range_processing"] = (min(p[1] for p in proc), max(p[1] for p in proc)) if proc else None
                L.append(f"| {impl} | {r['wall_s']} | {r['fps_overall']} | {r.get('peak_rss_mb')} | {r.get('peak_footprint_mb')} | "
                         f"{r['rss_slope_second_half_mb_per_min']} | {r['footprint_slope_second_half_mb_per_min']} | "
                         f"{r.get('rss_range_processing')} | "
                         f"{(r.get('compare') or {}).get('status', '—')} |")
        L.append("")
    path = B.results_dir(label) / "summary.md"
    path.write_text("\n".join(L) + "\n")
    return path


def cmd_report(a):
    p = write_summary(a.label, a.base)
    print(p.read_text())


def cmd_all(a):
    t = time.monotonic()
    before = B.app_state_snapshot()
    cmd_prepare(a)
    cmd_import(a)
    cmd_special(a)
    cmd_stages(a)
    cmd_latency(a)
    cmd_startup(a)
    if not a.no_longmem:
        cmd_longmem(a)
    after = B.app_state_snapshot()
    meta = {"elapsed_min": round((time.monotonic() - t) / 60, 1), "app_state_unchanged": before == after,
            "app_state_before": before, "app_state_after": after}
    B.write_json(B.results_dir(a.label) / "all.json", meta)
    print(f"all: {meta['elapsed_min']} 分，アプリの環境は{'変わっていない' if before == after else '変わった！'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prepare", "import", "special", "stages", "latency", "startup", "longmem", "all",
                                        "ab", "report"])
    ap.add_argument("--repo", type=Path, default=B.DEFAULT_REPO, help="測るリポジトリ / worktree（既定はこの bench のあるリポジトリ）")
    ap.add_argument("--label", default=None, help="結果の名前（results/<label>/）．既定は <ブランチ>-<HEAD 10 桁>")
    ap.add_argument("--base", default=None, help="report / summary で比べる別のラベル")
    ap.add_argument("--impls", default="py,swift")
    ap.add_argument("--clips", default=",".join(CLIPS))
    ap.add_argument("--modes", default="1,2")
    ap.add_argument("--depths", default="0,1")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1, help="各ケースの最初に捨てる回数（--save-ref ではこれが基準になる）")
    ap.add_argument("--save-ref", action="store_true", help="この測定の出力を基準（ref/）にする（HEAD で 1 度だけ）")
    ap.add_argument("--add-ref-rep", action="store_true",
                    help="基準（ref/）と照合し，違ったファイル・動画を非決定的として基準に記録する（基準の反復を足す．HEAD で使う）")
    ap.add_argument("--special-reps", type=int, default=1, help="special の各ケースの回数（--save-ref なら 1 回目が基準）")
    ap.add_argument("--base-repo", type=Path, help="ab：基準のリポジトリ / worktree")
    ap.add_argument("--cand-repo", type=Path, help="ab：候補のリポジトリ / worktree")
    ap.add_argument("--pairs", type=int, default=3, help="ab：基準→候補の組の数")
    ap.add_argument("--no-prepare", action="store_true", help="ab：サイドカーの更新と Swift のビルドをしない")
    ap.add_argument("--wait-others", type=float, default=0,
                    help="他の MotionLandmarker のプロセスがあれば，止めずにこの秒数まで終わるのを待つ（各測定の前）")
    ap.add_argument("--fresh", action="store_true", help="import.json の前の結果を捨てる（既定は同じキーのケースだけ上書き）")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--no-longmem", action="store_true")
    ap.add_argument("--live-seconds", type=float, default=10)
    ap.add_argument("--probe-frames", type=int, default=200)
    a = ap.parse_args()
    a.repo = a.repo.resolve()
    B.WAIT_OTHERS_S = a.wait_others
    g = B.git_info(a.repo)
    default_label = f"{re.sub(r'[^A-Za-z0-9_.-]', '_', g['branch'])}-{g['head'][:10]}" + ("-dirty" if g["dirty"] else "")
    if a.label is None:
        a.label = default_label
    a.impls = [x for x in a.impls.split(",") if x]
    a.clips = [x for x in a.clips.split(",") if x]
    a.modes = [int(x) for x in a.modes.split(",") if x]
    a.depths = [int(x) for x in a.depths.split(",") if x]
    print(f"repo={a.repo} label={a.label} data={B.data_root()}", flush=True)
    if a.command == "ab":
        if not a.base_repo or not a.cand_repo:
            raise SystemExit("ab には --base-repo と --cand-repo が要ります")
        if a.label is None or a.label == default_label:
            a.label = f"ab-{repo_key(a.base_repo.resolve())}-vs-{repo_key(a.cand_repo.resolve())}-{time.strftime('%m%d-%H%M')}"
    {"prepare": cmd_prepare, "import": cmd_import, "special": cmd_special, "stages": cmd_stages, "latency": cmd_latency,
     "startup": cmd_startup, "longmem": cmd_longmem, "all": cmd_all, "ab": cmd_ab, "report": cmd_report}[a.command](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
