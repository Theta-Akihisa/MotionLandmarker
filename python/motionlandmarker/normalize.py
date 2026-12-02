"""複数人モードの姿勢の正規化（人どうしを重ね合わせて比べるため）．Swift 版 PoseNormalizer.swift と同じ計算．

参考:
- V. Skobov, Y. Lepage, "Video-to-HamNoSys Automated Annotation System", LREC 2020 SignLang Workshop
  （https://aclanthology.org/2020.signlang-1.34/）4.1.2 節：両肩の距離を基準の長さ（base body distance = 1）として
  キーポイントを割る．
- mp2signal（https://github.com/vskobov/mp2signal）：両肩の中点を原点にし，肩の線がカメラと平行になるよう
  体を回してから，骨の長さを体の比率にそろえて向きだけを残す．
  （AGPL-3.0 のためコードや定数は使わず，手法だけを参考にして書いている）

正規化（normalize．人ごと・フレームごと）:
  pose の 3 次元座標には，ワールド座標（pose_world．メートル，x 右・y 下・z 奥）があればそれを使う．
  無ければ（古い録画）画像の正規化座標 (x, y, z) を高さ基準にそろえて使う: X = x·W/H，Y = y，Z = z·W/H
  （MediaPipe の z は x と同じ尺度なので幅で割り戻す）．画像の z は粗く，体の向きを大きく見誤ることがあるので
  ワールド座標を優先する．
  1. 原点：pose の両肩（11, 12）の中点．
  2. ヨーの補正：両肩のベクトル s = 左肩(11) − 右肩(12) について yaw = atan2(s.z, s.x) とし，
     pose の全点を縦軸まわりに −yaw 回す（x' = x·cos(yaw) + z·sin(yaw)，z' = −x·sin(yaw) + z·cos(yaw)）．
     肩の線がカメラと平行（正面向き）になる．
  3. ロールの補正：回したあとの肩のベクトルについて roll = atan2(s.y, s.x) とし，画像の面内で −roll 回す
     （x'' = x'·cos(roll) + y·sin(roll)，y'' = −x'·sin(roll) + y·cos(roll)）．肩の線が水平になる．
  4. 大きさ：3 次元の肩幅 |s| で割る（肩幅 = 1）．
  5. 手（21 点）と顔（478 点）は奥行きの基準が pose と違う（手は手首が原点）ので，ヨーでは回さない．
     各部位の基準点からの画像上の相対位置（高さ基準）を 3. と同じ角度で面内に回し，画像上の長さを肩幅単位に
     直す倍率を掛けてから，
     手は正規化した pose の手首（左 15 / 右 16）に，顔は正規化した両耳（7, 8）の中点に付け直す
     （顔の基準点は顔の左右端 234, 454 の中点）．頭の向きは消さない（人どうしの違いとして見せたいので）．
     倍率は，ワールド座標があれば両肩のベクトルを画像の面に写した長さどうしの比（ワールドの xy の長さ /
     画像の XY の長さ）を 4. の倍率に掛けたもの（画像の z を使わない）．体がほぼ真横（ワールドの xy の長さが
     肩幅の 0.3 未満）のときと，ワールド座標が無いときは，画像の X, Y, Z で測った肩幅で割る．
  結果は x が画像の右向き，y が下向き（画像と同じ）で，単位は肩幅．

骨の長さの合わせ込み（retarget．重ね合わせ表示のときだけ）:
  基準の人（グラフで選んだ人）の骨の長さに合わせ，向きだけを残す．
  上腕（肩 → 肘），前腕（肘 → 手首）は向きを保ったまま基準の人の長さにし，手は手首の移動に合わせて動かしたうえで
  手のひらの長さ（手首 0 → 中指の付け根 9）が基準の人と同じになるよう手首を中心に拡大縮小する．
  顔は顔の幅（234 ↔ 454）が基準の人と同じになるよう，付け直した位置を中心に拡大縮小する．
  これで体格の違いが消え，関節の角度の違いだけが重ね合わせに残る．
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .landmarks import Person

L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_EAR, R_EAR = 7, 8
FACE_LEFT, FACE_RIGHT = 234, 454
HAND_WRIST, HAND_MIDDLE_MCP = 0, 9
MIN_SHOULDER = 1e-4
SIDEWAYS = 0.3      # 両肩のベクトルの画像の面への写りがこれ未満（肩幅比）ならほぼ真横とみなす

# 骨の向きを比べる部位（表示名，始点，終点）．"pose:i" は pose の点，"left:i" / "right:i" は手の点
BONES = [
    ("左 上腕", "pose:13", "pose:11"), ("右 上腕", "pose:14", "pose:12"),
    ("左 前腕", "pose:15", "pose:13"), ("右 前腕", "pose:16", "pose:14"),
    ("左 手", "left:9", "left:0"), ("右 手", "right:9", "right:0"),
]
# ずれを示す点（表示名，点）．重ね合わせで基準の人から離れている点に印を付ける
JOINTS = [
    ("左 肘", "pose:13"), ("右 肘", "pose:14"), ("左 手首", "pose:15"), ("右 手首", "pose:16"),
    ("左 人差し指", "left:8"), ("右 人差し指", "right:8"), ("鼻", "pose:0"),
]


@dataclass
class NormPerson:
    """正規化した 1 人分の点（x, y．単位は肩幅，原点は両肩の中点）．pose は visibility を 3 列目に持つ．未検出は空配列."""
    pose: np.ndarray            # (33, 3)
    face: np.ndarray            # (478, 2) か空
    left_hand: np.ndarray       # (21, 2) か空
    right_hand: np.ndarray      # (21, 2) か空
    slot: int = 0

    def point(self, ref: str) -> np.ndarray | None:
        part, i = ref.split(":")
        a = {"pose": self.pose, "left": self.left_hand, "right": self.right_hand}[part]
        if len(a) <= int(i):
            return None
        return a[int(i), :2]


def _rot2(a: np.ndarray, roll: float) -> np.ndarray:
    """(N, 2) を面内で −roll 回す."""
    c, s = math.cos(roll), math.sin(roll)
    return np.stack([a[:, 0] * c + a[:, 1] * s, -a[:, 0] * s + a[:, 1] * c], axis=1)


def normalize(p: Person, aspect: float) -> NormPerson | None:
    """1 人分を正規化する（手順はモジュールの説明のとおり）．aspect は画像の幅 / 高さ．肩が取れなければ None."""
    if not p.has_pose:
        return None
    img = p.pose[:, :3] * (aspect, 1.0, aspect)
    use_world = len(p.pose_world) == len(p.pose)
    P = p.pose_world[:, :3] if use_world else img
    origin = (P[L_SHOULDER] + P[R_SHOULDER]) / 2
    P = P - origin
    s = P[L_SHOULDER] - P[R_SHOULDER]
    width = float(np.linalg.norm(s))
    if width < MIN_SHOULDER:
        return None
    yaw = math.atan2(s[2], s[0])
    cy, sy = math.cos(yaw), math.sin(yaw)
    x = P[:, 0] * cy + P[:, 2] * sy
    xy = np.stack([x, P[:, 1]], axis=1)
    sx = xy[L_SHOULDER] - xy[R_SHOULDER]
    roll = math.atan2(sx[1], sx[0])
    k = 1.0 / width
    pose_xy = _rot2(xy, roll) * k
    pose = np.concatenate([pose_xy, p.pose[:, 3:4]], axis=1)

    # 手と顔は画像上の長さを肩幅単位に直す（手順 5. の倍率）
    si = img[L_SHOULDER] - img[R_SHOULDER]
    img_xy, world_xy = float(np.linalg.norm(si[:2])), float(np.linalg.norm(s[:2]))
    if use_world and world_xy >= SIDEWAYS * width and img_xy >= MIN_SHOULDER:
        k_img = k * world_xy / img_xy
    else:
        img_width = float(np.linalg.norm(si))
        k_img = 1.0 / img_width if img_width >= MIN_SHOULDER else k

    def attach(a: np.ndarray, base: np.ndarray, anchor: np.ndarray) -> np.ndarray:
        rel = (a[:, :2] - base) * (aspect, 1.0)
        return _rot2(rel, roll) * k_img + anchor

    left = attach(p.left_hand, p.left_hand[HAND_WRIST, :2], pose_xy[L_WRIST]) if p.has_left else np.zeros((0, 2))
    right = attach(p.right_hand, p.right_hand[HAND_WRIST, :2], pose_xy[R_WRIST]) if p.has_right else np.zeros((0, 2))
    if p.has_face:
        base = (p.face[FACE_LEFT, :2] + p.face[FACE_RIGHT, :2]) / 2
        face = attach(p.face, base, (pose_xy[L_EAR] + pose_xy[R_EAR]) / 2)
    else:
        face = np.zeros((0, 2))
    return NormPerson(pose, face, left, right, p.slot)


def _set_length(start: np.ndarray, end: np.ndarray, length: float) -> np.ndarray:
    v = end - start
    n = float(np.linalg.norm(v))
    return end if n < 1e-9 else start + v / n * length


def retarget(n: NormPerson, ref: NormPerson) -> NormPerson:
    """骨の長さを基準の人（ref）に合わせる（向きは保つ．手順はモジュールの説明のとおり）."""
    pose = n.pose.copy()
    hands = {"left": n.left_hand.copy(), "right": n.right_hand.copy()}
    for side, sh, el, wr in (("left", L_SHOULDER, L_ELBOW, L_WRIST), ("right", R_SHOULDER, R_ELBOW, R_WRIST)):
        old_wrist = pose[wr, :2].copy()
        upper = float(np.linalg.norm(ref.pose[el, :2] - ref.pose[sh, :2]))
        fore = float(np.linalg.norm(ref.pose[wr, :2] - ref.pose[el, :2]))
        # 肘 → 手首の向きは元の肘から測る（肘を動かす前に取っておく）
        fore_dir = pose[wr, :2] - pose[el, :2]
        pose[el, :2] = _set_length(pose[sh, :2], pose[el, :2], upper)
        pose[wr, :2] = _set_length(pose[el, :2], pose[el, :2] + fore_dir, fore)
        h = hands[side]
        if len(h):
            h = h + (pose[wr, :2] - old_wrist)
            rh = ref.left_hand if side == "left" else ref.right_hand
            if len(rh):
                own = float(np.linalg.norm(h[HAND_MIDDLE_MCP] - h[HAND_WRIST]))
                target = float(np.linalg.norm(rh[HAND_MIDDLE_MCP] - rh[HAND_WRIST]))
                if own > 1e-9:
                    h = (h - h[HAND_WRIST]) * (target / own) + h[HAND_WRIST]
            hands[side] = h
    face = n.face
    if len(face) and len(ref.face):
        own = float(np.linalg.norm(face[FACE_RIGHT] - face[FACE_LEFT]))
        target = float(np.linalg.norm(ref.face[FACE_RIGHT] - ref.face[FACE_LEFT]))
        if own > 1e-9:
            center = (face[FACE_LEFT] + face[FACE_RIGHT]) / 2
            face = (face - center) * (target / own) + center
    return replace(n, pose=pose, face=face, left_hand=hands["left"], right_hand=hands["right"])


def bone_angle_diffs(n: NormPerson, ref: NormPerson) -> list[tuple[str, float]]:
    """骨の向きの差（度．0〜180）を部位ごとに返す（どちらかに無い部位は含まない）."""
    out = []
    for name, a, b in BONES:
        pa, pb, ra, rb = n.point(a), n.point(b), ref.point(a), ref.point(b)
        if pa is None or pb is None or ra is None or rb is None:
            continue
        v, w = pa - pb, ra - rb
        if np.linalg.norm(v) < 1e-9 or np.linalg.norm(w) < 1e-9:
            continue
        d = math.degrees(math.atan2(v[1], v[0]) - math.atan2(w[1], w[0]))
        out.append((name, abs((d + 180.0) % 360.0 - 180.0)))
    return out


def joint_offsets(n: NormPerson, ref: NormPerson) -> list[tuple[str, np.ndarray, float]]:
    """ずれを示す点ごとに（表示名，その人の位置，基準の人からの距離［肩幅］）を返す."""
    out = []
    for name, j in JOINTS:
        p, r = n.point(j), ref.point(j)
        if p is not None and r is not None:
            out.append((name, p, float(np.linalg.norm(p - r))))
    return out
