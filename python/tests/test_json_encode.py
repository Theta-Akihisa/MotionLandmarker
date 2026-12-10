"""録画の JSON・CSV の行をテンプレートで作る（recorder._face_text など）．json.dump(indent=2) と repr(float) で
作っていたときと同じ文字列になる（ランダム・境界値・NaN/inf・部位の欠け・人数）."""
from __future__ import annotations

import json

import numpy as np
import pytest

import motionlandmarker.recorder as rec
from motionlandmarker.landmarks import FACE_COUNT, HAND_COUNT, POSE_COUNT, Person

SPECIAL = [0.0, -0.0, 1e-7, -1e-7, 1e22, -1e22, 5e-324, 1.7976931348623157e308, 0.1, 1 / 3, 123456789.0, 1.0]


def _arr(rng, n, cols, special, dtype=np.float64, bad=None):
    a = rng.normal(0, 1, (n, cols)) * 10.0 ** rng.integers(-8, 8, (n, cols))
    if special:
        idx = rng.integers(0, n * cols, 40)
        a.ravel()[idx] = rng.choice(SPECIAL, 40)
    if bad is not None:
        a[rng.integers(0, n), rng.integers(0, cols)] = bad
    with np.errstate(over="ignore"):      # float32 にすると 1e308 などは inf になる（json.dumps に戻る場合）
        return a.astype(dtype)


def _person(rng, special=True, bad=None, numbered=None, dtype=None):
    dtype = dtype or (np.float32 if rng.random() < 0.2 else np.float64)

    def part(n, cols):
        r = rng.random()
        if r < 0.25:
            return np.zeros((0, cols))
        if r < 0.3:
            return _arr(rng, n - 1, cols, special, dtype)          # 点の数が違う（書かない）
        return _arr(rng, n, cols, special, dtype, bad if rng.random() < 0.3 else None)
    p = Person(pose=part(POSE_COUNT, 4), face=part(FACE_COUNT, 3), left_hand=part(HAND_COUNT, 3),
               right_hand=part(HAND_COUNT, 3))
    if numbered if numbered is not None else rng.random() < 0.8:
        p.slot = int(rng.integers(1, 9))
        p.bbox = tuple(np.float32(v) if dtype == np.float32 else float(v) for v in rng.random(4))
        if rng.random() < 0.7:
            p.pose_world = _arr(rng, POSE_COUNT, 3, special, dtype)
        if rng.random() < 0.5:
            p.distance_m = float(rng.choice([rng.random() * 5, 1e-7, -0.0, 1e22]))
        if rng.random() < 0.5:
            p.shoulder_m = np.float32(rng.random()) if dtype == np.float32 else float(rng.random())
    elif rng.random() < 0.5:
        p.bbox = (0.1, 0.2, 0.3, 0.4)        # 番号なし（slot 0）の枠は書かない
    return p


def _old(item):
    return rec._JsonArrayWriter.encode(item)


def _check_person_items(i, ts, p):
    assert rec._face_text(i, ts, p) == _old({"frame": i, "timestamp_ms": ts,
                                              "landmarks": rec._xyz_json(p.face, FACE_COUNT)})
    assert rec._hand_text(i, ts, p) == _old({"frame": i, "timestamp_ms": ts,
                                              "left": rec._xyz_json(p.left_hand, HAND_COUNT),
                                              "right": rec._xyz_json(p.right_hand, HAND_COUNT)})
    assert rec._pose_text(i, ts, p) == _old({"frame": i, "timestamp_ms": ts, "landmarks": rec._pose_json(p.pose)})


@pytest.mark.parametrize("seed", range(40))
def test_templates_match_json_dumps(seed):
    rng = np.random.default_rng(seed)
    bad = [None, None, float("nan"), float("inf"), -float("inf")][seed % 5]
    for k in range(6):
        i, ts = int(rng.integers(0, 10**6)), int(rng.integers(-10, 10**9))
        p = _person(rng, special=seed % 2 == 0, bad=bad)
        _check_person_items(i, ts, p)
        people = [_person(rng, special=seed % 3 == 0, bad=bad) for _ in range(k)]
        assert rec._people_text(i, ts, people) == _old({"frame": i, "timestamp_ms": ts,
                                                         "people": [rec._person_json(q) for q in people]})


def test_finite_items_use_templates(monkeypatch):
    """NaN・inf の無い要素は json.dumps を使わない（テンプレートで作る）."""
    rng = np.random.default_rng(3)
    items = [(_person(rng, dtype=np.float64), [_person(rng, dtype=np.float64) for _ in range(1, 6)])
             for _ in range(5)]
    for p, ps in items:      # テンプレートを先に作っておく
        rec._face_text(0, 0, p), rec._hand_text(0, 0, p), rec._pose_text(0, 0, p), rec._people_text(0, 0, ps)

    def no_json(item):
        raise AssertionError("json.dumps を使った")
    monkeypatch.setattr(rec._JsonArrayWriter, "encode", staticmethod(no_json))
    for p, ps in items:
        rec._face_text(1, 2, p), rec._hand_text(1, 2, p), rec._pose_text(1, 2, p), rec._people_text(1, 2, ps)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_falls_back_to_json(value):
    """NaN・inf を含む要素は json.dumps と同じ（NaN・Infinity）."""
    rng = np.random.default_rng(1)
    p = _person(rng, special=False, numbered=True)
    p.pose = _arr(rng, POSE_COUNT, 4, False)
    p.face = _arr(rng, FACE_COUNT, 3, False)
    p.left_hand = _arr(rng, HAND_COUNT, 3, False)
    p.right_hand = _arr(rng, HAND_COUNT, 3, False)
    p.pose_world = _arr(rng, POSE_COUNT, 3, False)
    for attr in ("pose", "face", "left_hand", "right_hand", "pose_world"):
        q = Person(**{k: getattr(p, k) for k in ("pose", "face", "left_hand", "right_hand", "pose_world",
                                                 "bbox", "slot", "distance_m", "shoulder_m")})
        a = getattr(q, attr).copy()
        a[3, 1] = value
        setattr(q, attr, a)
        _check_person_items(5, 99, q)
        text = rec._people_text(5, 99, [p, q])
        assert text == _old({"frame": 5, "timestamp_ms": 99, "people": [rec._person_json(x) for x in (p, q)]})
        assert ("NaN" if value != value else "Infinity") in text
    for attr in ("distance_m", "shoulder_m"):
        q = Person(pose=p.pose, bbox=p.bbox, slot=2, **{attr: value})
        assert rec._people_text(0, 0, [q]) == _old({"frame": 0, "timestamp_ms": 0, "people": [rec._person_json(q)]})
    q = Person(pose=p.pose, bbox=(0.1, value, 0.2, 0.3), slot=2)
    assert rec._people_text(0, 0, [q]) == _old({"frame": 0, "timestamp_ms": 0, "people": [rec._person_json(q)]})


def test_whole_file_matches_json_dump(tmp_path):
    """_JsonArrayWriter で書き上げたファイルは json.dump(配列, indent=2) と同じ（0 件・1 件・複数件）."""
    rng = np.random.default_rng(7)
    for n in (0, 1, 4):
        people_items, texts = [], []
        for i in range(n):
            ps = [_person(rng) for _ in range(int(rng.integers(0, 4)))]
            people_items.append({"frame": i, "timestamp_ms": i * 33, "people": [rec._person_json(q) for q in ps]})
            texts.append(rec._people_text(i, i * 33, ps))
        w = rec._JsonArrayWriter(tmp_path / f"p{n}.json")
        for t in texts:
            w.write(t)
        w.close()
        assert (tmp_path / f"p{n}.json").read_text() == json.dumps(people_items, indent=2)


@pytest.mark.parametrize("seed", range(10))
def test_csv_cols_match_repr(seed):
    """CSV の座標の列は repr(float(v)) と同じ文字列になる（csv.writer が float を repr で書く）."""
    import csv
    import io
    rng = np.random.default_rng(seed)
    for dtype in (np.float64, np.float32):
        for count, cols in ((FACE_COUNT, 3), (HAND_COUNT, 3), (HAND_COUNT, 4)):
            a = _arr(rng, count, cols, True, dtype, bad=[None, float("nan"), float("inf")][seed % 3])
            old = [repr(float(v)) for row in a for v in row[:3]]
            new, ref = io.StringIO(), io.StringIO()
            csv.writer(new, lineterminator="\n").writerow([1, 2] + rec._xyz_cols(a, count))
            csv.writer(ref, lineterminator="\n").writerow([1, 2] + old)
            assert new.getvalue() == ref.getvalue()
        pose = _arr(rng, POSE_COUNT, 4, True, dtype)
        new, ref = io.StringIO(), io.StringIO()
        csv.writer(new, lineterminator="\n").writerow(np.asarray(pose, np.float64).ravel().tolist())
        csv.writer(ref, lineterminator="\n").writerow([repr(float(v)) for row in pose for v in row])
        assert new.getvalue() == ref.getvalue()
    assert rec._xyz_cols(np.zeros((0, 3)), HAND_COUNT) == [""] * (HAND_COUNT * 3)
    ints = np.ones((HAND_COUNT, 3), np.int64)        # 整数の配列でも 1.0 と書く（repr(float(v)) と同じ）
    assert rec._xyz_cols(ints, HAND_COUNT)[0] == 1.0 and isinstance(rec._xyz_cols(ints, HAND_COUNT)[0], float)


@pytest.mark.parametrize("i, ts", [(np.int64(3), 33), (3, np.int64(33)), (True, 33), (3, False), (3, 33.5),
                                   (3, np.float64(33.0)), (np.int32(3), np.int32(33)), (3.0, 33)])
def test_non_int_frame_or_timestamp_same_as_json(i, ts):
    """frame・timestamp_ms が Python の int でなければ json.dumps と同じ（書けない型なら同じ例外）."""
    rng = np.random.default_rng(11)
    p = _person(rng, special=False, numbered=True, dtype=np.float64)
    ps = [p, _person(rng, special=False, numbered=True, dtype=np.float64)]
    cases = [
        (rec._face_text, p, {"frame": i, "timestamp_ms": ts, "landmarks": rec._xyz_json(p.face, FACE_COUNT)}),
        (rec._hand_text, p, {"frame": i, "timestamp_ms": ts, "left": rec._xyz_json(p.left_hand, HAND_COUNT),
                             "right": rec._xyz_json(p.right_hand, HAND_COUNT)}),
        (rec._pose_text, p, {"frame": i, "timestamp_ms": ts, "landmarks": rec._pose_json(p.pose)}),
        (rec._people_text, ps, {"frame": i, "timestamp_ms": ts, "people": [rec._person_json(q) for q in ps]}),
    ]
    for fn, arg, item in cases:
        try:
            expected = _old(item)
        except TypeError:
            with pytest.raises(TypeError):
                fn(i, ts, arg)
            continue
        assert fn(i, ts, arg) == expected
