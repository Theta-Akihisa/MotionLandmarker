"""複数人モードの正規化（python/motionlandmarker/normalize.py）の照合用データを作る．

Swift 版（PoseNormalizer.swift）が同じ結果を出すことを `MotionLandmarker --selftest --normalize-fixture` で
確かめるための入力と期待値を fixtures/normalize_cases.json に書く．正規化の仕様を変えたら作り直す:

    uv run --project python python scripts/make_normalize_fixture.py

入力は合成した骨格（ワールド座標あり / なし）と，ultralytics 同梱の bus.jpg から検出した人物（任意．
ultralytics が無ければ省く）．
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from motionlandmarker import metrics as M
from motionlandmarker import normalize as N
from motionlandmarker.landmarks import Frame, Person

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "normalize_cases.json"
W, H = 1280, 720


def synthetic(seed: int, yaw: float, roll: float, scale: float, off, world: bool) -> Person:
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 0.3, (33, 3))
    base[11], base[12] = [0.2, 0, 0], [-0.2, 0, 0]
    base[13], base[14] = [0.3, 0.35, 0.05], [-0.3, 0.35, 0.0]
    base[15], base[16] = [0.25, 0.65, -0.1], [-0.35, 0.6, 0.05]
    hand = rng.normal(0, 0.05, (21, 3)); hand[0] = 0
    face = rng.normal(0, 0.05, (478, 3))

    def R(P):
        cr, sr = math.cos(roll), math.sin(roll)
        x = P[:, 0] * cr - P[:, 1] * sr; y = P[:, 0] * sr + P[:, 1] * cr
        cy, sy = math.cos(yaw), math.sin(yaw)
        return np.stack([x * cy - P[:, 2] * sy, y, x * sy + P[:, 2] * cy], 1)

    def img(P):
        a = W / H
        return np.stack([P[:, 0] / a, P[:, 1], P[:, 2] / a], 1)

    placed = R(base) * scale + np.asarray(off)
    pose = np.concatenate([img(placed), rng.uniform(0.3, 1.0, (33, 1))], 1)
    pose[:, 2] += rng.normal(0, 0.05, 33)        # 画像の z は粗い
    return Person(pose=pose, pose_world=R(base) * 0.4 if world else np.zeros((0, 3)),
                  left_hand=img(hand * scale + placed[15]), right_hand=img(hand[::-1] * scale + placed[16]),
                  face=img(face * scale + placed[[7, 8]].mean(0)))


def detected() -> list[list[Person]]:
    """bus.jpg を少しずつずらした 2 フレームで検出した人物（フレームごと）．ultralytics が無ければ空."""
    try:
        import cv2
        import ultralytics
        from motionlandmarker.detectors import MODE_MULTI
        from motionlandmarker.pipeline import Pipeline
    except ImportError:
        return []
    bus = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    img = cv2.resize(bus, (int(bus.shape[1] * H / bus.shape[0]), H))
    pipe = Pipeline(MODE_MULTI)
    out = []
    for i in range(8):
        canvas = np.zeros((H, W, 3), np.uint8)
        x = 100 + i * 4
        canvas[:, x:x + img.shape[1]] = img[:, :W - x]
        res = pipe.process(canvas, i * 33)
        if i >= 6:
            out.append(res.frame.numbered_people())
    pipe.close()
    return out


def arr(a: np.ndarray) -> list:
    return np.asarray(a, float).round(10).tolist()


def person_json(p: Person) -> dict:
    return {"slot": p.slot, "pose": arr(p.pose), "world": arr(p.pose_world), "face": arr(p.face),
            "left": arr(p.left_hand), "right": arr(p.right_hand)}


def norm_json(n: N.NormPerson | None) -> dict | None:
    if n is None:
        return None
    return {"pose": arr(n.pose), "face": arr(n.face), "left": arr(n.left_hand), "right": arr(n.right_hand)}


def main() -> int:
    aspect = W / H
    frames = [
        [synthetic(1, 0.0, 0.0, 1.0, (0.4, 0.4, 0), True), synthetic(2, 0.6, 0.2, 0.7, (1.1, 0.5, 0.1), True)],
        [synthetic(3, -0.5, -0.3, 1.3, (0.8, 0.3, 0), True), synthetic(4, 0.3, 0.1, 0.9, (1.2, 0.45, 0), False)],
    ]
    for i, fr in enumerate(frames):
        for j, p in enumerate(fr):
            p.slot = j + 1
    real = detected()
    if real:
        frames += real
    else:
        print("ultralytics が無いため検出した人物は含めない", file=sys.stderr)
    cases = []
    prev: dict[int, Frame] = {}
    for t, people in enumerate(frames):
        ts = t * 33
        norms = {p.slot: N.normalize(p, aspect) for p in people}
        ref_slot = min(s for s, n in norms.items() if n is not None)
        ref = norms[ref_slot]
        entries = []
        for p in people:
            n = norms[p.slot]
            fr = Frame(timestamp_ms=ts, person=p)
            e = {"input": person_json(p), "normalized": norm_json(n),
                 "metrics": M.compute(fr, prev.get(p.slot), aspect=aspect)}
            if n is not None and p.slot != ref_slot:
                e["retargeted"] = norm_json(N.retarget(n, ref))
                e["bone_angle_diffs"] = [[k, v] for k, v in N.bone_angle_diffs(n, ref)]
                e["joint_offsets"] = [[k, arr(pt), d] for k, pt, d in N.joint_offsets(N.retarget(n, ref), ref)]
            entries.append(e)
        # 速度は直前のケースの同じ番号の人物との差（ケースの並びを連続したフレームとみなす）
        prev = {p.slot: Frame(timestamp_ms=ts, person=p) for p in people}
        cases.append({"timestamp_ms": ts, "reference": ref_slot, "people": entries})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"aspect": aspect, "tolerance": 1e-6,
                   "note": "scripts/make_normalize_fixture.py で生成．各ケースは連続したフレームとして扱う",
                   "cases": cases}, f, ensure_ascii=False, separators=(",", ":"))
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB, {len(cases)} cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
