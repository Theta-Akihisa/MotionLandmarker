"""テスト用の合成データ（骨格・深度マップ・映像）．モデルを使わずに作れるもの."""
from __future__ import annotations

import math

import numpy as np

from motionlandmarker.landmarks import Frame, Person


def skeleton(seed: int = 0):
    """3 次元の骨格（33 点．高さ基準）と手（21 点），顔（478 点）．左肩は +x（画像の右）."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 0.3, (33, 3))
    base[11], base[12] = [0.2, 0, 0], [-0.2, 0, 0]
    base[13], base[14] = [0.3, 0.35, 0.05], [-0.3, 0.35, 0.0]
    base[15], base[16] = [0.25, 0.65, -0.1], [-0.35, 0.6, 0.05]
    hand = rng.normal(0, 0.05, (21, 3)); hand[0] = 0
    face = rng.normal(0, 0.05, (478, 3))
    return base, hand, face


def place(base, hand, face, yaw=0.0, roll=0.0, scale=1.0, off=(0.5, 0.5, 0.0), aspect=16 / 9,
          noisy_z=None, world=True, slot=0, bbox=None) -> Person:
    """骨格を画像に写した Person（画像の正規化座標）．体は面内でロールしてからヨーを向く．
    world=True ならワールド座標（位置と大きさに依存しない）も付ける．noisy_z は画像の z に足す雑音の乱数生成器."""
    def R(P):
        cr, sr = math.cos(roll), math.sin(roll)
        x = P[:, 0] * cr - P[:, 1] * sr; y = P[:, 0] * sr + P[:, 1] * cr
        cy, sy = math.cos(yaw), math.sin(yaw)
        return np.stack([x * cy - P[:, 2] * sy, y, x * sy + P[:, 2] * cy], 1)

    def R2(P):      # 手と顔は面内のロールだけ（MediaPipe の手は手首が原点で，奥行きの基準が pose と違う）
        cr, sr = math.cos(roll), math.sin(roll)
        return np.stack([P[:, 0] * cr - P[:, 1] * sr, P[:, 0] * sr + P[:, 1] * cr, P[:, 2]], 1)

    def img(P):     # 高さ基準 → 画像の正規化座標
        return np.stack([P[:, 0] / aspect, P[:, 1], P[:, 2] / aspect], 1)

    placed = R(base) * scale + np.asarray(off, float)
    pose = np.concatenate([img(placed), np.ones((33, 1))], 1)
    if noisy_z is not None:
        pose[:, 2] += noisy_z.normal(0, 0.3, 33)
    return Person(pose=pose, pose_world=R(base) * 0.4 if world else np.zeros((0, 3)),
                  left_hand=img(R2(hand) * scale + placed[15]), right_hand=img(R2(hand[::-1]) * scale + placed[16]),
                  face=img(R2(face) * scale + placed[[7, 8]].mean(0)), slot=slot, bbox=bbox)


def bbox_of(p: Person) -> tuple[float, float, float, float]:
    pts = np.concatenate([p.pose[:, :2], p.left_hand[:, :2], p.right_hand[:, :2]])
    lo, hi = np.clip(pts.min(0), 0, 1), np.clip(pts.max(0), 0, 1)
    return float(lo[0]), float(lo[1]), float(hi[0] - lo[0]), float(hi[1] - lo[1])


def people(n: int = 2, aspect: float = 16 / 9, t: float = 0.0) -> list[Person]:
    """横に並んだ n 人（人物番号 1..n，枠つき）．t で少しずつ動く."""
    out = []
    for i in range(n):
        base, hand, face = skeleton(10 + i)
        x = (i + 0.5) / n * aspect
        p = place(base, hand, face, yaw=0.3 * (i - 0.5) + 0.1 * t, roll=0.05 * t, scale=0.5 + 0.1 * i,
                  off=(x, 0.35 + 0.01 * t, 0.0), aspect=aspect, slot=i + 1)
        p.bbox = bbox_of(p)
        out.append(p)
    return out


def multi_frame(people_: list[Person], ts: int) -> Frame:
    return Frame(timestamp_ms=ts, person=people_[0], others=list(people_[1:]))


# ---------------------------------------------------------------- 深度マップ

W, H, F = 640, 360, 500.0


def plane_depth(yaw_deg: float, dist: float, shoulder_m: float = 0.4):
    """カメラから dist [m] にある，ヨー yaw の平面（胸）を写した深度マップと，両肩を平面上に置いた pose (33, 4)."""
    yaw = math.radians(yaw_deg)
    n = np.array([-math.sin(yaw), 0.0, math.cos(yaw)]); c = np.array([0.0, 0.0, dist])
    u, v = np.meshgrid(np.arange(W) + 0.0, np.arange(H) + 0.0)
    ray = np.stack([(u - W / 2) / F, (v - H / 2) / F, np.ones_like(u)], -1)
    t = (n @ c) / (ray @ n)
    depth = (ray * t[..., None])[..., 2]
    tdir = np.array([math.cos(yaw), 0.0, math.sin(yaw)])
    L = c + tdir * shoulder_m / 2 + [0, -0.1, 0]
    R = c - tdir * shoulder_m / 2 + [0, -0.1, 0]
    pose = np.zeros((33, 4)); pose[:, 3] = 1
    for i, P in ((11, L), (12, R)):
        pose[i, :2] = (P[0] / P[2] * F + W / 2) / W, (P[1] / P[2] * F + H / 2) / H
    return depth.astype(np.float32), pose
