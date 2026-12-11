"""出力（JSON / CSV）の基準との照合.

- 基準（ref/<impl>/<case>/）は HEAD の出力．manifest.json に各ファイルの sha256 と「基準の反復でバイトが毎回同じだったか」
  （deterministic）と，同じでなかったファイルの反復間の数値の差の最大（noise）を持つ．
- 照合：deterministic なファイルは cmp（バイト一致）で比べる．そうでないファイルは構造（キー・行数・数値以外の値・空欄）が
  同じかと，数値の差の最大を出す（基準の反復の差の範囲に収まるか）．
- 動画（mp4）：フレーム数（デコードして数える）は常に一致を求める．Python 版はバイト一致（sha256）．Swift 版は基準の動画との
  フレームごとの PSNR の最小が SWIFT_VIDEO_MIN_PSNR（45 dB）以上なら psnr_ok（VideoToolbox の符号化はフレームを渡す間隔で
  変わるため）．基準の動画は ref/ に保存する.
- フレーム数は CSV の行数と JSON の配列の長さでも比べる.
"""
from __future__ import annotations

import csv
import filecmp
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

from benchlib import sha256, write_json

COMPARED_SUFFIXES = (".json", ".csv")


def output_files(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")
                  if p.is_file() and p.suffix in COMPARED_SUFFIXES and p.relative_to(root) != Path("manifest.json"))


def video_files(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*.mp4") if p.is_file())


def video_info(path: Path) -> dict:
    """バイトの sha256，デコードしたフレーム数，フレームごとの画素の md5（ffmpeg framemd5）をまとめた sha256."""
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "framemd5", "-"],
                       capture_output=True, text=True)
    lines = [ln.rsplit(",", 1)[-1].strip() for ln in r.stdout.splitlines() if ln and not ln.startswith("#")]
    import hashlib
    return {"sha256": sha256(path), "frames": len(lines) if r.returncode == 0 else -1,
            "framemd5_sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest()}


def min_psnr(a: Path, b: Path) -> float | None:
    """2 つの動画のフレームごとの PSNR（Y・U・V の平均）の最小．同じなら inf."""
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(a), "-i", str(b), "-lavfi",
                        "[0:v][1:v]psnr=stats_file=-", "-f", "null", "-"], capture_output=True, text=True)
    vals = []
    for ln in r.stdout.splitlines():
        m = re.search(r"psnr_avg:(\S+)", ln)
        if m:
            vals.append(float("inf") if m.group(1) == "inf" else float(m.group(1)))
    return min(vals) if vals else None


# Swift 版の動画の照合の基準：フレームごとの PSNR（Y・U・V の平均）の最小がこれ以上なら合格（psnr_ok）．
# AVAssetWriter（VideoToolbox の H.264）の符号化は，フレームを渡す間隔で結果が変わる（描いた画像が同じでも，基準のコードを
# 同じ速さで 2 回流して 40 フレーム違うことがあった．差は全体に 1 階調程度で PSNR 49〜51 dB）ため，画素の一致は求めない
SWIFT_VIDEO_MIN_PSNR = 45.0


def compare_videos(ref: Path, out: Path, manifest: dict | None) -> dict:
    """動画の照合．返り値：{"status", "files": {rel: {...}}}．
    フレーム数は常に一致を求める．Swift 版（manifest の meta.impl が swift）は基準とのフレームごとの PSNR の最小が
    SWIFT_VIDEO_MIN_PSNR 以上なら psnr_ok（画素まで同じなら same_pixels）．それ以外（Python 版）はバイト一致を求める."""
    vids = (manifest or {}).get("videos")
    if vids is None:
        return {"status": "no_reference", "files": {}}
    swift = (manifest or {}).get("meta", {}).get("impl") == "swift"
    status = "identical"
    files = {}
    out_v = video_files(out)
    if sorted(vids) != out_v:
        return {"status": "DIFFERENT", "reason": f"動画の集合が違う（基準 {sorted(vids)[:5]}，出力 {out_v[:5]}）", "files": {}}
    rank = {"identical": 0, "same_pixels": 1, "psnr_ok": 2, "DIFFERENT": 3}
    for rel, rv in vids.items():
        info = video_info(out / rel)
        d = {"frames": info["frames"], "ref_frames": rv["frames"], "bytes_same": info["sha256"] == rv["sha256"],
             "pixels_same": info["framemd5_sha256"] == rv["framemd5_sha256"]}
        if info["frames"] != rv["frames"]:
            v = "DIFFERENT"
        elif d["bytes_same"]:
            v = "identical"
        elif not swift:
            v = "DIFFERENT"         # Python 版（OpenCV）の動画はバイトまで毎回同じ
        elif d["pixels_same"]:
            v = "same_pixels"
        else:
            p = min_psnr(out / rel, ref / rel)
            d["min_psnr"] = p
            v = "psnr_ok" if p is not None and p >= SWIFT_VIDEO_MIN_PSNR else "DIFFERENT"
        d["verdict"] = v
        files[rel] = d
        if rank[v] > rank[status]:
            status = v
    ps = [d["min_psnr"] for d in files.values() if d.get("min_psnr") is not None]
    return {"status": status, "files": files, "min_psnr": min(ps) if ps else None}


def frame_counts(root: Path) -> dict[str, int]:
    """各 CSV の行数（見出しを除く）と各 JSON の配列の長さ."""
    out = {}
    for rel in output_files(root):
        p = root / rel
        if p.suffix == ".csv":
            with open(p, newline="") as f:
                out[rel] = max(0, sum(1 for _ in f) - 1)
        else:
            try:
                data = json.loads(p.read_text())
                out[rel] = len(data) if isinstance(data, list) else -1
            except Exception:
                out[rel] = -1
    return out


def _pattern(path: str) -> str:
    """差のあった場所の型（配列の添字を [] にまとめる）."""
    return re.sub(r"\[\d+\]", "[]", path)


class _Diff:
    def __init__(self):
        self.max_abs = 0.0
        self.count = 0
        self.where: dict[str, float] = {}     # 場所の型 -> 差の最大
        self.structure: str | None = None    # 構造の違い（最初の 1 つ）

    def number(self, path: str, a: float, b: float):
        if a == b or (math.isnan(a) and math.isnan(b)):
            return
        d = abs(a - b)
        self.count += 1
        self.max_abs = max(self.max_abs, d)
        k = _pattern(path)
        self.where[k] = max(self.where.get(k, 0.0), d)

    def struct(self, path: str, what: str):
        if self.structure is None:
            self.structure = f"{path}: {what}"

    def as_dict(self) -> dict:
        top = sorted(self.where.items(), key=lambda kv: -kv[1])[:12]
        return {"structure": self.structure, "numeric_diffs": self.count, "max_abs": self.max_abs,
                "where": {k: v for k, v in top}}


def _walk(a, b, path: str, d: _Diff):
    if isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            d.struct(path, f"{a!r} != {b!r}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        d.number(path, float(a), float(b))
    elif isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            d.struct(path, f"keys {sorted(set(a) ^ set(b))[:5]}")
        for k in a.keys() & b.keys():
            _walk(a[k], b[k], f"{path}.{k}", d)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            d.struct(path, f"len {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            _walk(x, y, f"{path}[{i}]", d)
    elif a != b:
        d.struct(path, f"{str(a)[:40]!r} != {str(b)[:40]!r}")


def _num(s: str):
    try:
        return float(s)
    except ValueError:
        return None


def diff_files(a: Path, b: Path) -> dict:
    """構造と数値の差（バイトが違うファイルについて）."""
    d = _Diff()
    if a.suffix == ".json":
        try:
            _walk(json.loads(a.read_text()), json.loads(b.read_text()), "$", d)
        except Exception as e:
            d.struct("$", f"読めない: {e}")
    else:
        with open(a, newline="") as fa, open(b, newline="") as fb:
            ra, rb = list(csv.reader(fa)), list(csv.reader(fb))
        if len(ra) != len(rb):
            d.struct("rows", f"{len(ra)} != {len(rb)}")
        header = ra[0] if ra else []
        for i, (x, y) in enumerate(zip(ra, rb)):
            if len(x) != len(y):
                d.struct(f"row {i}", f"cols {len(x)} != {len(y)}")
                continue
            for j, (u, v) in enumerate(zip(x, y)):
                if u == v:
                    continue
                col = header[j] if j < len(header) else str(j)
                nu, nv = _num(u), _num(v)
                if nu is None or nv is None:
                    d.struct(f"row {i} {col}", f"{u!r} != {v!r}")
                else:
                    d.number(f"[{i}].{col}", nu, nv)
    return d.as_dict()


def compare_dirs(ref: Path, out: Path, manifest: dict | None = None) -> dict:
    """out を ref と比べる．manifest があれば deterministic なファイルだけバイト一致を求める.
    返り値：{"status": identical | within_noise | DIFFERENT, "files": {rel: {...}}, "frames": {...}}"""
    files = {}
    status = "identical"
    ref_files, out_files = output_files(ref), output_files(out)
    if ref_files != out_files:
        missing = sorted(set(ref_files) - set(out_files))
        extra = sorted(set(out_files) - set(ref_files))
        return {"status": "DIFFERENT", "reason": f"ファイルの集合が違う（無い {missing[:5]}，余分 {extra[:5]}）"}
    for rel in ref_files:
        a, b = ref / rel, out / rel
        if filecmp.cmp(a, b, shallow=False):
            files[rel] = {"same": True}
            continue
        info = diff_files(a, b)
        info["same"] = False
        det = (manifest or {}).get("files", {}).get(rel, {}).get("deterministic", True)
        noise = (manifest or {}).get("files", {}).get(rel, {}).get("noise_max_abs", 0.0)
        info["deterministic_in_ref"] = det
        info["noise_max_abs"] = noise
        noise_structure = (manifest or {}).get("files", {}).get(rel, {}).get("noise_structure")
        if det or (info["structure"] is not None and not noise_structure):
            info["verdict"] = "DIFFERENT"
            status = "DIFFERENT"
        elif info["structure"] is not None:
            # 基準の反復でも構造（人数・検出の有無）が揺れたファイル
            info["verdict"] = "exceeds_noise"
            if status in ("identical", "within_noise"):
                status = "exceeds_noise"
        elif info["max_abs"] <= noise * 1.0000001:
            info["verdict"] = "within_noise"
            if status == "identical":
                status = "within_noise"
        else:
            # 基準の反復の差より大きい（3 回の反復で見た範囲は狭い見積もりなので，失敗ではなく目立つ印として出す）
            info["verdict"] = "exceeds_noise"
            if status in ("identical", "within_noise"):
                status = "exceeds_noise"
        files[rel] = info
    fr, fo = frame_counts(ref), frame_counts(out)
    if fr != fo:
        status = "DIFFERENT"
    video = compare_videos(ref, out, manifest)
    vs = video["status"]
    if vs == "DIFFERENT":
        status = "DIFFERENT"
    elif vs == "psnr_ok" and status == "identical":
        status = "psnr_ok"          # JSON / CSV はバイト一致，Swift 版の動画は PSNR の基準で合格
    return {"status": status, "files": {k: v for k, v in files.items() if not v["same"]},
            "identical_files": sum(1 for v in files.values() if v["same"]), "total_files": len(files),
            "frames_equal": fr == fo, "video": video}


def save_ref(out: Path, ref: Path, meta: dict) -> None:
    """out の JSON / CSV と動画を基準として保存する（動画は sha256・フレーム数・framemd5 も manifest に）."""
    if ref.exists():
        shutil.rmtree(ref)
    for rel in output_files(out):
        dst = ref / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out / rel, dst)
    videos = {}
    for rel in video_files(out):
        dst = ref / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out / rel, dst)
        videos[rel] = {**video_info(dst), "bytes_deterministic": True, "pixels_deterministic": True,
                       "noise_min_psnr": None}
    manifest = {"meta": meta, "frames": frame_counts(ref),
                "files": {rel: {"sha256": sha256(ref / rel), "deterministic": True, "noise_max_abs": 0.0,
                                "noise_where": {}} for rel in output_files(ref)},
                "videos": videos}
    write_json(ref / "manifest.json", manifest)


def update_noise(ref: Path, cmp_result: dict) -> None:
    """基準を作った測定の反復で基準と違ったファイルを「非決定的」にし，差の最大を記録する."""
    mpath = ref / "manifest.json"
    manifest = json.loads(mpath.read_text())
    for rel, info in cmp_result.get("files", {}).items():
        f = manifest["files"].setdefault(rel, {})
        f["deterministic"] = False
        f["noise_max_abs"] = max(f.get("noise_max_abs", 0.0), info.get("max_abs", 0.0))
        where = f.setdefault("noise_where", {})
        for k, v in info.get("where", {}).items():
            where[k] = max(where.get(k, 0.0), v)
        if info.get("structure"):
            f["noise_structure"] = info["structure"]
    for rel, d in (cmp_result.get("video") or {}).get("files", {}).items():
        v = manifest.get("videos", {}).get(rel)
        if v is None or d.get("frames") != d.get("ref_frames"):
            continue
        if not d["bytes_same"]:
            v["bytes_deterministic"] = False
        if not d["pixels_same"]:
            v["pixels_deterministic"] = False
            p = d.get("min_psnr")
            if p is not None:
                v["noise_min_psnr"] = p if v.get("noise_min_psnr") is None else min(v["noise_min_psnr"], p)
    write_json(mpath, manifest)


def load_manifest(ref: Path) -> dict | None:
    p = ref / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else None
