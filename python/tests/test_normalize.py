"""normalize（複数人モードの正規化）：不変性と，照合データ fixtures/normalize_cases.json との一致."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from motionlandmarker import metrics as M
from motionlandmarker import normalize as N
from motionlandmarker.landmarks import Frame, Person

from _synth import place, skeleton
from conftest import REPO, load_fixture_script

ASPECT = 1280 / 720
FIXTURE = REPO / "fixtures" / "normalize_cases.json"


@pytest.fixture(scope="module")
def sk():
    return skeleton(0)


@pytest.fixture(scope="module")
def ref(sk):
    return N.normalize(place(*sk, off=(0.5, 0.5, 0)), ASPECT)


@pytest.mark.parametrize("yaw, roll, scale, off", [
    (0.6, 0.0, 1.0, (0.3, 0.4, 0.0)),
    (-0.5, 0.3, 0.6, (1.2, 0.6, 0.1)),
    (0.0, -0.4, 1.7, (0.8, 0.2, 0.0)),
])
def test_pose_invariant_to_position_scale_yaw_roll(sk, ref, yaw, roll, scale, off):
    """同じ骨格を別の位置・大きさ・ヨー・ロールで写しても，正規化した pose は同じ（画像の z の雑音は使われない）."""
    p = place(*sk, yaw=yaw, roll=roll, scale=scale, off=off, noisy_z=np.random.default_rng(1))
    n = N.normalize(p, ASPECT)
    assert np.abs(n.pose[:, :2] - ref.pose[:, :2]).max() < 1e-9
    if yaw == 0:    # 手と顔はヨーで回さないので，ヨーが無いときだけ一致する
        assert np.abs(n.left_hand - ref.left_hand).max() < 1e-9
        assert np.abs(n.right_hand - ref.right_hand).max() < 1e-9
        assert np.abs(n.face - ref.face).max() < 1e-9


def test_pose_invariant_without_world(sk):
    """ワールド座標が無い（古い録画）ときは画像の座標で同じ不変性（雑音なし）."""
    r = N.normalize(place(*sk, world=False), ASPECT)
    n = N.normalize(place(*sk, roll=0.3, scale=0.7, off=(1.0, 0.3, 0.0), world=False), ASPECT)
    assert np.abs(n.pose[:, :2] - r.pose[:, :2]).max() < 1e-9


def test_normalized_frame(ref):
    """肩幅 = 1，原点 = 両肩の中点，肩は水平．visibility は 3 列目にそのまま."""
    assert abs(np.linalg.norm(ref.pose[11, :2] - ref.pose[12, :2]) - 1) < 1e-9
    assert np.allclose((ref.pose[11, :2] + ref.pose[12, :2]) / 2, 0)
    assert abs(ref.pose[11, 1] - ref.pose[12, 1]) < 1e-9
    assert ref.pose[11, 0] > 0            # 左肩は右（+x）
    assert np.allclose(ref.pose[:, 2], 1.0)
    assert ref.left_hand.shape == (21, 2) and ref.face.shape == (478, 2)


def test_missing_parts():
    assert N.normalize(Person(), ASPECT) is None
    p = Person(pose=np.zeros((33, 4)))                # 両肩が同じ点
    assert N.normalize(p, ASPECT) is None
    base, hand, face = skeleton(3)
    q = place(base, hand, face)
    q.left_hand = np.zeros((0, 3)); q.face = np.zeros((0, 3))
    n = N.normalize(q, ASPECT)
    assert n.left_hand.shape == (0, 2) and n.face.shape == (0, 2) and n.right_hand.shape == (21, 2)


def test_retarget(sk, ref):
    """基準の人と同じなら変わらない．骨の長さは基準に合い，向きは保つ."""
    r = N.retarget(ref, ref)
    assert np.allclose(r.pose, ref.pose) and np.allclose(r.left_hand, ref.left_hand) and np.allclose(r.face, ref.face)
    other = N.normalize(place(*skeleton(5), yaw=0.2, roll=0.1), ASPECT)
    other.pose[13, :2] *= 1.3     # 上腕を長くする
    rt = N.retarget(other, ref)
    for a, b in ((11, 13), (13, 15), (12, 14), (14, 16)):
        assert abs(np.linalg.norm(rt.pose[a, :2] - rt.pose[b, :2])
                   - np.linalg.norm(ref.pose[a, :2] - ref.pose[b, :2])) < 1e-9
    # 上腕の向きは保つ
    v0, v1 = other.pose[13, :2] - other.pose[11, :2], rt.pose[13, :2] - rt.pose[11, :2]
    assert abs(math.atan2(v0[1], v0[0]) - math.atan2(v1[1], v1[0])) < 1e-9
    # 手のひらの長さ・顔の幅は基準に合う
    for h, rh in ((rt.left_hand, ref.left_hand), (rt.right_hand, ref.right_hand)):
        assert abs(np.linalg.norm(h[9] - h[0]) - np.linalg.norm(rh[9] - rh[0])) < 1e-9
    assert abs(np.linalg.norm(rt.face[454] - rt.face[234]) - np.linalg.norm(ref.face[454] - ref.face[234])) < 1e-9
    # 手は付け直した手首に付いている
    assert np.allclose(rt.left_hand[0], rt.pose[15, :2]) and np.allclose(rt.right_hand[0], rt.pose[16, :2])


def test_bone_angle_diffs_and_offsets(ref):
    assert all(d == pytest.approx(0, abs=1e-9) for _, d in N.bone_angle_diffs(ref, ref))
    assert len(N.bone_angle_diffs(ref, ref)) == len(N.BONES)
    assert all(d == pytest.approx(0, abs=1e-12) for _, _, d in N.joint_offsets(ref, ref))
    bent = N.NormPerson(ref.pose.copy(), ref.face, ref.left_hand, ref.right_hand)
    # 左前腕（肘 13 → 手首 15）を肘のまわりに 90 度回す
    e = bent.pose[13, :2]; v = bent.pose[15, :2] - e
    bent.pose[15, :2] = e + np.array([-v[1], v[0]])
    d = dict(N.bone_angle_diffs(bent, ref))
    assert d["左 前腕"] == pytest.approx(90.0, abs=1e-6) and d["右 前腕"] == pytest.approx(0, abs=1e-9)
    assert all(0 <= x <= 180 for x in d.values())


# ---------------------------------------------------------------- 照合データ（Swift 版と共有）

def _pts(a, cols):
    a = np.asarray(a, float)
    return a.reshape(-1, cols) if a.size else np.zeros((0, cols))


def _person(d) -> Person:
    return Person(pose=_pts(d["pose"], 4), pose_world=_pts(d["world"], 3), face=_pts(d["face"], 3),
                  left_hand=_pts(d["left"], 3), right_hand=_pts(d["right"], 3), slot=d["slot"])


def _close(a, b, tol):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, (a.shape, b.shape)
    if a.size:
        assert np.abs(a - b).max() <= tol, np.abs(a - b).max()


def _norm_close(n, d, tol):
    if d is None:
        assert n is None
        return
    assert n is not None
    _close(n.pose, _pts(d["pose"], 3), tol)
    for attr, key in (("face", "face"), ("left_hand", "left"), ("right_hand", "right")):
        _close(getattr(n, attr), _pts(d[key], 2), tol)


@pytest.fixture(scope="module")
def fixture_data():
    with open(FIXTURE, encoding="utf-8") as f:
        return json.load(f)


def test_fixture_matches_current_code(fixture_data):
    """照合データの入力を今のコードで計算し直すと，期待値（正規化・指標・retarget・骨の向き・ずれ）と一致する.
    各ケースは連続したフレーム（速度は直前のケースの同じ番号の人との差）."""
    aspect, tol = fixture_data["aspect"], fixture_data["tolerance"]
    assert len(fixture_data["cases"]) >= 2
    prev: dict[int, Frame] = {}
    for case in fixture_data["cases"]:
        ts = case["timestamp_ms"]
        people = [_person(e["input"]) for e in case["people"]]
        norms = {p.slot: N.normalize(p, aspect) for p in people}
        ref = norms[case["reference"]]
        for p, e in zip(people, case["people"]):
            n = norms[p.slot]
            _norm_close(n, e["normalized"], tol)
            got = M.compute(Frame(timestamp_ms=ts, person=p), prev.get(p.slot), aspect=aspect)
            assert set(got) == set(e["metrics"]), (p.slot, set(got) ^ set(e["metrics"]))
            for k, v in e["metrics"].items():
                # 角度は ±180 をまたぐことがあるので差を折り返す
                diff = abs(got[k] - v)
                if "Angle" in k or "Direction" in k:
                    diff = min(diff, 360 - diff)
                assert diff <= max(tol, tol * abs(v)), (k, got[k], v)
            if "retargeted" in e:
                rt = N.retarget(n, ref)
                _norm_close(rt, e["retargeted"], tol)
                got_b = N.bone_angle_diffs(n, ref)
                assert [k for k, _ in got_b] == [k for k, _ in e["bone_angle_diffs"]]
                for (_, a), (_, b) in zip(got_b, e["bone_angle_diffs"]):
                    assert abs(a - b) <= tol
                got_j = N.joint_offsets(rt, ref)
                assert [k for k, _, _ in got_j] == [k for k, _, _ in e["joint_offsets"]]
                for (_, pa, da), (_, pb, db) in zip(got_j, e["joint_offsets"]):
                    _close(pa, pb, tol)
                    assert abs(da - db) <= tol
        prev = {p.slot: Frame(timestamp_ms=ts, person=p) for p in people}


@pytest.fixture
def fixture_script(tmp_path, monkeypatch):
    """scripts/make_normalize_fixture.py を読み込む（書き出し先は tmp，YOLO の検出は使わない）."""
    mod = load_fixture_script()
    monkeypatch.setattr(mod, "OUT", tmp_path / "normalize_cases.json")
    monkeypatch.setattr(mod, "detected", lambda: [])
    return mod


def test_fixture_reproducible_by_script(fixture_data, fixture_script):
    """照合データの合成した骨格のケースは，scripts/make_normalize_fixture.py と同じ計算でそのまま作り直せる
    （正規化の仕様を変えて照合データを作り直し忘れると落ちる）．bus.jpg の検出のケースは YOLO が要るので比べない."""
    assert fixture_script.main() == 0
    with open(fixture_script.OUT, encoding="utf-8") as f:
        fresh = json.load(f)
    assert fresh["aspect"] == fixture_data["aspect"]
    n = len(fresh["cases"])
    assert n == 2
    tol = fixture_data["tolerance"]

    def walk(a, b, path="$"):
        if isinstance(a, dict):
            assert set(a) == set(b), path
            for k in a:
                walk(a[k], b[k], f"{path}.{k}")
        elif isinstance(a, list):
            assert len(a) == len(b), path
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}[{i}]")
        elif isinstance(a, float) or isinstance(b, float):
            assert abs(a - b) <= max(tol, tol * abs(b)), (path, a, b)
        else:
            assert a == b, path
    walk(fresh["cases"], fixture_data["cases"][:n])
