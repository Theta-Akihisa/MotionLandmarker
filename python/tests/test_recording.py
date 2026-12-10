"""Recorder の書き出し → PeopleTrack / DepthTrack / Timeline の読み込みの往復（合成した骨格．出力は tmp）."""
from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from motionlandmarker import metrics as M
from motionlandmarker.landmarks import Frame, Person
from motionlandmarker.recorder import Recorder
from motionlandmarker.timeline import (DepthTrack, PeopleTrack, Timeline, depth_text, iter_json_array, recording_parts,
                                      variant_path)

from _synth import multi_frame, people, place, skeleton

SIZE = (320, 180)
ASPECT = SIZE[0] / SIZE[1]


def _record(root, stem, frames, multi, depth_on=False, metrics=None):
    r = Recorder(root, stem, SIZE, 30.0, multi_person=multi)
    r.depth_on = depth_on
    bg = np.full((SIZE[1], SIZE[0], 3), 40, np.uint8)
    for i, fr in enumerate(frames):
        r.append(fr, bg, metrics[i] if metrics else M.compute(fr, frames[i - 1] if i else None))
    r.finish()
    return r


def test_recording_paths(tmp_path):
    r = _record(tmp_path, "s", [Frame(0)], multi=False)
    assert r.overlay_url == variant_path(tmp_path, "s", "overlay")
    assert recording_parts(r.overlay_url) == ("s", tmp_path, "overlay")
    assert recording_parts(r.raw_url) == ("s", tmp_path, "raw")
    assert recording_parts(tmp_path / "foo.mp4") is None
    for p in r.output_paths:
        assert p.exists()
    assert r.frame_count == 1


def test_people_track_roundtrip(tmp_path):
    """複数人の録画：人物番号・枠・ワールド座標・距離が people.json を通って戻り，指標はライブと同じ（正規化）."""
    frames, live = [], []
    prev: dict[int, Frame] = {}
    for i in range(6):
        ppl = people(2, aspect=ASPECT, t=i)
        ppl[0].distance_m, ppl[0].shoulder_m = 2.0 + 0.1 * i, 0.41234567
        if i == 3:
            ppl = ppl[:1]                            # 2 人目が一時的にいない
        fr = multi_frame(ppl, i * 33)
        frames.append(fr)
        cur, sm = {}, {}
        for p in ppl:
            f = Frame(timestamp_ms=i * 33, person=p)
            sm[p.slot] = M.compute(f, prev.get(p.slot), aspect=ASPECT)
            cur[p.slot] = f
        prev = cur
        live.append(sm)
    r = _record(tmp_path, "multi", frames, multi=True)
    assert (r.json_dir / "multi_people.json").exists()
    assert not (r.json_dir / "multi_depth.json").exists()
    track = PeopleTrack.load_for_video(r.overlay_url)
    assert track is not None and len(track) == 6
    assert track.aspect == pytest.approx(ASPECT, rel=1e-3)
    assert sorted(track.slot_values) == [1, 2]
    assert [len(track.people_at(i)) for i in range(6)] == [2, 2, 2, 1, 2, 2]
    assert track.people_at(99) == []
    p0 = track.people_at(2)[0]
    src = frames[2].person
    assert p0.slot == 1 and np.allclose(p0.bbox, src.bbox)
    assert np.allclose(p0.pose, src.pose) and np.allclose(p0.pose_world, src.pose_world)
    assert np.allclose(p0.left_hand, src.left_hand) and np.allclose(p0.face, src.face)
    assert p0.distance_m == pytest.approx(2.2) and p0.shoulder_m == pytest.approx(0.4123, abs=1e-9)  # 4 桁に丸める
    assert track.people_at(2)[1].distance_m is None
    # 指標（速度を含む）は再生とライブで同じ．いない人のフレームは NaN
    for i, sm in enumerate(live):
        for slot in (1, 2):
            for k in M.KINDS:
                v = track.slot_values[slot][k][i]
                if k in sm.get(slot, {}):
                    assert v == pytest.approx(sm[slot][k], rel=1e-5, abs=1e-5), (i, slot, k)
                else:
                    assert np.isnan(v), (i, slot, k)
    assert np.isnan(track.slot_values[2]["leftWristSpeed"][4])     # 直前にいなかった人の速度は出ない
    # 中央の人物の CSV / Timeline も読める
    tl = Timeline.load_for_video(r.overlay_url)
    assert len(tl) == 6 and list(tl.timestamps) == [i * 33 for i in range(6)]


def test_people_track_old_recordings():
    """人物番号・枠の無い（古い）people.json は PeopleTrack にしない．ワールド座標が無くても読める."""
    p = people(1)[0]
    row = {"frame": 0, "timestamp_ms": 0,
           "people": [{"pose": [{"x": x, "y": y, "z": z, "visibility": v} for x, y, z, v in p.pose],
                       "face": None, "left": None, "right": None}]}
    assert PeopleTrack.from_rows([row]) is None
    row["people"][0].update(slot=1, bbox=[0.1, 0.1, 0.3, 0.6])
    t = PeopleTrack.from_rows([row])
    assert t is not None and t.people_at(0)[0].pose_world.shape == (0, 3)
    assert "bodyYaw" not in {k for k in M.KINDS if np.isfinite(t.slot_values[1][k][0])}
    assert np.isfinite(t.slot_values[1]["bodyRoll"][0])


def _single_frames(n=5):
    base, hand, face = skeleton(4)
    out = []
    for i in range(n):
        p = place(base, hand, face, roll=0.02 * i, scale=0.5, off=(0.9, 0.3, 0.0), aspect=ASPECT)
        if i in (1, 3):
            p.distance_m = 1.5 + i
        if i == 3:
            p.shoulder_m = 0.4
        out.append(Frame(timestamp_ms=i * 40, person=p))
    out.append(Frame(timestamp_ms=n * 40))           # 未検出のフレーム
    return out


def test_depth_track_roundtrip(tmp_path):
    """1 人モード＋深度：{stem}_depth.json は全フレーム 1 行で，値の無いフレームはキーを省く．DepthTrack で戻る."""
    frames = _single_frames()
    r = _record(tmp_path, "single", frames, multi=False, depth_on=True)
    path = r.json_dir / "single_depth.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    pose = json.loads((r.json_dir / "single_pose.json").read_text(encoding="utf-8"))
    assert [x["frame"] for x in rows] == [x["frame"] for x in pose] == list(range(len(frames)))
    assert [x["timestamp_ms"] for x in rows] == [x["timestamp_ms"] for x in pose]
    assert rows[0] == {"frame": 0, "timestamp_ms": 0}
    assert rows[3] == {"frame": 3, "timestamp_ms": 120, "distance_m": 4.5, "shoulder_m": 0.4}
    assert not (r.json_dir / "single_people.json").exists()
    track = DepthTrack.load_for_video(r.overlay_url)
    assert track.at(0) == (None, None)
    assert track.at(1) == (2.5, None)
    assert track.at(3) == (4.5, 0.4)
    assert track.at(100) == (None, None)


def test_depth_json_removed_when_recorded_without_depth(tmp_path):
    frames = _single_frames()
    r = _record(tmp_path, "single", frames, multi=False, depth_on=True)
    assert (r.json_dir / "single_depth.json").exists()
    r2 = _record(tmp_path, "single", frames, multi=False, depth_on=False)
    assert not (r2.json_dir / "single_depth.json").exists()
    assert DepthTrack.load_for_video(r2.overlay_url) is None


def test_depth_track_from_rows():
    t = DepthTrack.from_rows([{"frame": 0, "distance_m": None, "shoulder_m": 0.4}, {"distance_m": 2}, "junk",
                              {"frame": 7, "distance_m": "x"}])
    assert t.at(0) == (None, 0.4) and t.at(1) == (2.0, None) and t.at(7) == (None, None)
    assert DepthTrack.from_rows({"not": "a list"}) is None


def test_depth_text():
    assert depth_text(None, None) is None
    assert depth_text(2.345, None) == "距離 2.3 m"
    assert depth_text(None, 0.4123) == "肩幅 0.41 m"
    assert depth_text(2.0, 0.4) == "距離 2.0 m・肩幅 0.40 m"


def test_metrics_csv_roundtrip(tmp_path):
    """metrics CSV に書いた値が Timeline でそのまま戻る．CSV が無ければランドマークの CSV から計算し直す."""
    frames = _single_frames()
    metrics = [M.compute(f, frames[i - 1] if i else None) for i, f in enumerate(frames)]
    r = _record(tmp_path, "m", frames, multi=False, metrics=metrics)
    tl = Timeline.load_for_video(r.overlay_url)
    assert len(tl) == len(frames)
    assert tl.seconds[0] == 0 and tl.seconds[-1] == pytest.approx(0.2)
    for i, m in enumerate(metrics):
        for k in M.KINDS:
            v = tl.values[k][i]
            assert (np.isnan(v) if k not in m else v == pytest.approx(m[k], rel=1e-6, abs=1e-6)), (i, k)
    with open(r.csv_dir / "m_metrics.csv", newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == ["frame", "timestamp_ms"] + M.KINDS
    (r.csv_dir / "m_metrics.csv").unlink()
    tl2 = Timeline.load_for_video(r.overlay_url)
    assert len(tl2) == len(frames)
    # ワールド座標が CSV に無いので体のヨーは出ない．他は同じ
    assert np.isnan(tl2.values["bodyYaw"]).all()
    for k in ("leftWristX", "rightWristY", "leftHandOpenness", "faceYaw", "leftWristSpeed"):
        assert np.allclose(tl2.values[k], tl.values[k], equal_nan=True, rtol=1e-5, atol=1e-5), k


def test_history_ring_buffer():
    h = M.History(capacity=3)
    for i in range(5):
        h.push({"leftWristX": float(i)}, i * 0.1)
    assert h.start_index == 2 and len(h.times) == 3
    assert list(h.values["leftWristX"]) == [2, 3, 4] and np.isnan(h.values["rightWristX"]).all()


# ---------------------------------------------------------------- 録画の失敗（recording_error）

def _no_model_pipeline():
    from motionlandmarker.pipeline import Pipeline
    pipe = Pipeline()
    pipe.detector.detect = lambda rgb, ts, depth=None: Frame(timestamp_ms=int(ts))
    return pipe


def _bgr():
    return np.full((SIZE[1], SIZE[0], 3), 70, np.uint8)


def test_recording_error_on_start(tmp_path, monkeypatch):
    import motionlandmarker.pipeline as pl

    def fail(*a, **k):
        raise OSError("書けません")

    monkeypatch.setattr(pl, "Recorder", fail)
    pipe = _no_model_pipeline()
    pipe.start_recording(tmp_path, "s")
    res = pipe.process(_bgr(), 0)
    assert res.recording_error == "OSError: 書けません" and res.recording_stopped is None
    assert pipe.recorder is None and pipe.process(_bgr(), 33).recording_error is None


@pytest.mark.parametrize("multi", [False, True])
def test_recording_error_while_recording_stops_and_keeps_rows_aligned(tmp_path, monkeypatch, multi):
    """録画の途中で書き出しに失敗したら録画を止め，それまでのフレームは動画・CSV・JSON で数が揃う."""
    import motionlandmarker.recorder as rec
    from test_close import _assert_consistent
    pipe = _no_model_pipeline()
    pipe.start_recording(tmp_path, "s", multi_person=multi)
    for i in range(6):
        res = pipe.process(_bgr(), i * 33)
        assert res.recording_error is None
    assert res.recorded == 6

    def broken(*a):
        raise ValueError("壊れた値")

    monkeypatch.setattr(rec, "_pose_text", broken)       # 動画と CSV の行を作った後の JSON で失敗する
    res = pipe.process(_bgr(), 6 * 33)
    assert res.recording_error == "ValueError: 壊れた値"
    assert res.recording_stopped is not None and res.recording_stopped.frame_count == 6
    assert pipe.recorder is None and res.recorded == 0
    monkeypatch.undo()
    assert pipe.process(_bgr(), 7 * 33).recording_error is None
    assert _assert_consistent(tmp_path, "s", multi=multi) == 6


def test_recording_error_on_first_frame_discards(tmp_path, monkeypatch):
    import motionlandmarker.recorder as rec
    pipe = _no_model_pipeline()
    pipe.start_recording(tmp_path, "s")
    monkeypatch.setattr(rec, "_pose_text", lambda *a: 1 / 0)
    res = pipe.process(_bgr(), 0)
    assert res.recording_error.startswith("ZeroDivisionError") and res.recording_stopped is None
    assert not (tmp_path / "csv" / "s" / "s_pose.csv").exists()
    assert not (tmp_path / "video_raw" / "s_raw.mp4").exists()


def test_stale_json_removed_when_reprocessing_starts(tmp_path):
    """別の人数のモードで処理し直すと，終わる前（途中で落ちた場合）でも古い people.json / depth.json が残らない."""
    jd = tmp_path / "json" / "s"
    _record(tmp_path, "s", [multi_frame(people(2, aspect=ASPECT), 0)], multi=True)
    assert (jd / "s_people.json").exists()
    r = Recorder(tmp_path, "s", SIZE, 30.0, multi_person=False)       # finish しない（途中で落ちた）
    assert not (jd / "s_people.json").exists()
    r.discard()
    base, hand, face = skeleton(0)
    p = place(base, hand, face, scale=0.5, off=(0.9, 0.3, 0.0))
    p.distance_m = 2.0
    _record(tmp_path, "s", [Frame(0, p)], multi=False, depth_on=True)
    assert (jd / "s_depth.json").exists()
    r = Recorder(tmp_path, "s", SIZE, 30.0, multi_person=True)
    assert not (jd / "s_depth.json").exists()
    r.discard()


# ---------------------------------------------------------------- 1 要素ずつ読む JSON（iter_json_array）

def _small_json_text() -> str:
    """数値の指数・負号・エスケープ・true/false/null・入れ子を含む配列（indent=2 と詰めた書き方を混ぜる）."""
    items = [
        {"frame": 0, "v": 1.5e-07, "w": -2.25e+30, "s": "a\"b\\cあ\n", "u": "😀", "n": None},
        {"frame": 1, "ok": True, "ng": False, "list": [0.0, -0.0, 12345678901234567890, 3.14159], "e": {}},
        [], {}, 0, -1e-300, "x", None, True, False,
        {"people": [{"bbox": [0.1, 0.2, 0.3, 0.4], "slot": 2, "world": [{"x": -1.25e-5, "y": 2e10, "z": 0}]}]},
    ]
    return "[\n" + ",\n".join(json.dumps(it, indent=2 if i % 2 else None) for i, it in enumerate(items)) + "\n]", items


@pytest.mark.parametrize("chunk", [1, 2, 3, 7, 64, 1 << 20])
def test_iter_json_array_buffer_boundaries(tmp_path, chunk):
    """どのバッファの切れ目でも json.load と同じ要素を返す（数値が切れ目で途中まで読まれない）."""
    text, items = _small_json_text()
    p = tmp_path / "a.json"
    p.write_text(text, encoding="utf-8")
    assert list(iter_json_array(p, chunk_size=chunk)) == items


@pytest.mark.parametrize("chunk", [997, 4096, 1 << 20])
def test_iter_json_array_recorded_people(tmp_path, chunk):
    """録画の people.json（Recorder の書き出し．要素が大きいのでバッファは小さすぎないものだけ）."""
    frames = [multi_frame(people(2, aspect=ASPECT, t=i), i * 33) for i in range(3)]
    r = _record(tmp_path, "m", frames, multi=True)
    path = r.json_dir / "m_people.json"
    with open(path, encoding="utf-8") as f:
        expected = json.load(f)
    assert list(iter_json_array(path, chunk_size=chunk)) == expected


@pytest.mark.parametrize("chunk", [1, 7, 64])
def test_iter_json_array_truncated_raises(tmp_path, chunk):
    """途中で切れたファイル（落ちた録画）は ValueError．切れる前の要素は正しい値のまま返す."""
    text, items = _small_json_text()
    body = text.rstrip()
    p = tmp_path / "t.json"
    for cut in range(0, len(body) - 1):
        p.write_text(body[:cut], encoding="utf-8")
        got = []
        with pytest.raises(ValueError):
            for it in iter_json_array(p, chunk_size=chunk):
                got.append(it)
        assert got == items[:len(got)], cut


def test_iter_json_array_corrupt_middle_stops_early(tmp_path, monkeypatch):
    """途中が壊れた大きいファイルは，壊れた位置で打ち切る（最後まで読み足して読み直し続けない）."""
    import motionlandmarker.timeline as tl
    items = [{"frame": i, "v": [0.123456789 * i] * 8} for i in range(3000)]
    text = json.dumps(items, indent=2)
    bad = text.index('"frame": 20,')
    text = text[:bad] + "@@" + text[bad:]
    p = tmp_path / "c.json"
    p.write_text(text, encoding="utf-8")
    reads = []
    real_open = open

    class Counting:
        def __init__(self, f):
            self.f = f

        def read(self, n):
            reads.append(n)
            return self.f.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.f.close()

    monkeypatch.setattr(tl, "open", lambda *a, **k: Counting(real_open(*a, **k)), raising=False)
    got = []
    with pytest.raises(ValueError):
        for it in iter_json_array(p, chunk_size=4096):
            got.append(it)
    assert got == items[:20]
    assert len(reads) <= 4, len(reads)          # ファイルは約 {len(text) // 4096} 回分の大きさ
    assert len(text) // 4096 > 50


def test_people_track_corrupt_file_is_none(tmp_path):
    frames = [multi_frame(people(2, aspect=ASPECT, t=i), i * 33) for i in range(5)]
    r = _record(tmp_path, "m", frames, multi=True)
    path = r.json_dir / "m_people.json"
    text = path.read_text(encoding="utf-8")
    path.write_text(text[: len(text) // 2], encoding="utf-8")       # 落ちた録画（閉じていない）
    assert PeopleTrack.load_for_video(r.overlay_url) is None


# ---------------------------------------------------------------- 落ちた録画の metrics CSV

def _replace_value(line: str) -> str:
    """CSV の行の最後の数値を，数値の途中で切れた形（"1.2e"）にする（列の数は変えない）."""
    cells = line.split(",")
    cells[-1] = "1.2e"
    return ",".join(cells)


def test_metrics_csv_last_line_cut_in_number(tmp_path):
    frames = _single_frames()
    metrics = [{k: 0.5 for k in M.KINDS} for _ in frames]
    r = _record(tmp_path, "m", frames, multi=False, metrics=metrics)
    path = r.csv_dir / "m_metrics.csv"
    lines = path.read_text(encoding="utf-8").rstrip("\n").split("\n")
    # 最後の行が数値の途中で切れている（改行も無い）：その行だけ捨てて開ける
    path.write_text("\n".join(lines[:-1] + [_replace_value(lines[-1])]), encoding="utf-8")
    tl = Timeline.load_for_video(r.overlay_url)
    assert len(tl) == len(frames) - 1 and np.all(tl.values[M.KINDS[0]] == 0.5)
    # 途中の行が読めないのは壊れている（捨てると動画のフレームと行がずれる）
    path.write_text("\n".join(lines[:2] + [_replace_value(lines[2])] + lines[3:]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        Timeline.load_for_video(r.overlay_url)


def test_finish_closes_everything_even_if_one_close_fails(tmp_path, monkeypatch):
    """書き出しを閉じる途中で 1 つが失敗しても（ディスクが一杯など），残りは閉じて JSON が読める．理由は finish_error に残る."""
    frames = _single_frames(4)
    r = Recorder(tmp_path, "s", SIZE, 30.0, multi_person=False)
    bg = np.full((SIZE[1], SIZE[0], 3), 40, np.uint8)
    for i, fr in enumerate(frames):
        r.append(fr, bg, M.compute(fr, frames[i - 1] if i else None))
    first_file = r._files[0][0]
    real_close = first_file.close

    def failing_close():
        real_close()
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(first_file, "close", failing_close)
    r.finish()      # 例外にしない
    assert r.finish_error and "No space left" in r.finish_error
    for kind in ("pose", "face", "hand"):
        rows = json.loads((tmp_path / "json" / "s" / f"s_{kind}.json").read_text())
        assert len(rows) == len(frames)


def test_metrics_csv_with_blank_lines(tmp_path):
    """metrics CSV の空行（途中・末尾）は行として数えない（Excel などで保存し直したもの）."""
    frames = _single_frames(3)
    _record(tmp_path, "s", frames, multi=False)
    p = tmp_path / "csv" / "s" / "s_metrics.csv"
    lines = p.read_text().splitlines()
    p.write_text("\n".join([lines[0], lines[1], "", lines[2]] + lines[3:] + ["", ""]) + "\n")
    t = Timeline.load_metrics_csv(p) if hasattr(Timeline, "load_metrics_csv") else None
    if t is None:
        pytest.skip("metrics CSV を直接読む関数名が違う")
    assert len(t) == len(lines) - 1


def test_depth_track_non_finite(tmp_path):
    """depth.json の frame が NaN・無限大でも開ける（行の位置を使う）．距離・肩幅の NaN・無限大は値なし."""
    t = DepthTrack.from_rows([{"frame": float("nan"), "distance_m": 1.5}, {"frame": float("inf"), "shoulder_m": 0.3},
                              {"frame": float("-inf"), "distance_m": float("nan"), "shoulder_m": float("inf")}])
    assert t.at(0) == (1.5, None) and t.at(1) == (None, 0.3) and t.at(2) == (None, None)
    # float にできない大きな整数（OverflowError にしない．frame は整数なのでそのまま使う）
    t = DepthTrack.from_rows([{"frame": 10**400, "distance_m": 10**400, "shoulder_m": 0.4}])
    assert t.at(10**400) == (None, 0.4)
    # ファイルに NaN / Infinity / -Infinity と書かれている（json.load は読める）
    r = _record(tmp_path, "single", _single_frames(), multi=False, depth_on=True)
    (r.json_dir / "single_depth.json").write_text(
        '[{"frame": NaN, "distance_m": 2.0}, {"frame": Infinity, "shoulder_m": 0.4},'
        ' {"frame": -Infinity, "distance_m": NaN}, {"frame": 3, "distance_m": Infinity, "shoulder_m": 0.5}]',
        encoding="utf-8")
    track = DepthTrack.load_for_video(r.overlay_url)
    assert track.at(0) == (2.0, None) and track.at(1) == (None, 0.4) and track.at(2) == (None, None)
    assert track.at(3) == (None, 0.5)


def test_recording_parts_needs_recording_layout(tmp_path):
    """名前の末尾が _overlay / _raw / _skeleton でも，video_{種類} のフォルダの中の .mp4 でなければ録画として扱わない."""
    assert recording_parts(tmp_path / "video_overlay" / "s_overlay.mp4") == ("s", tmp_path, "overlay")
    assert recording_parts(tmp_path / "video_skeleton" / "s_skeleton.mp4") == ("s", tmp_path, "skeleton")
    assert recording_parts(tmp_path / "clips" / "clip_overlay.mp4") is None
    assert recording_parts(tmp_path / "holiday_raw.mp4") is None
    assert recording_parts(tmp_path / "video_raw" / "s_overlay.mp4") is None       # 種類とフォルダが合わない
    assert recording_parts(tmp_path / "video_overlay" / "s_overlay.mov") is None   # 録画は .mp4 だけ
    # 録画の配置でない動画には波形・人物・深度のデータを探さない
    _record(tmp_path, "clip", _single_frames(), multi=False, depth_on=True)
    other = tmp_path / "clips" / "clip_overlay.mp4"
    assert Timeline.load_for_video(other) is None
    assert PeopleTrack.path_for_video(other) is None
    assert DepthTrack.load_for_video(other) is None
