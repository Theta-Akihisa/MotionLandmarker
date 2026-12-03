"""MediaPipe / YOLO のモデルを読むテスト（ultralytics 同梱の bus.jpg を使う）．uv sync --extra multi が必要."""
from __future__ import annotations

import json

import numpy as np
import pytest

from motionlandmarker import normalize as N
from motionlandmarker.detectors import MODE_MULTI, MODE_OVERLAY, MODE_SINGLE
from motionlandmarker.pipeline import Pipeline
from motionlandmarker.timeline import PeopleTrack

from conftest import REPO, load_fixture_script, pump

pytestmark = pytest.mark.models


@pytest.fixture
def pipeline():
    pytest.importorskip("ultralytics")
    pipes = []

    def make(mode):
        p = Pipeline(mode)
        pipes.append(p)
        return p
    yield make
    for p in pipes:
        p.close()


def test_single_mode_detects_person(pipeline, bus_frames):
    pipe = pipeline(MODE_SINGLE)
    res = None
    for i, f in enumerate(bus_frames[:3]):
        res = pipe.process(f, i * 33)
    assert res.frame.person.has_pose
    assert res.frame.numbered_people() == [] and res.tiles == [] and res.overlay is None
    assert res.image.shape == bus_frames[0].shape
    assert "leftWristX" in res.metrics or "rightWristX" in res.metrics or "bodyRoll" in res.metrics


def test_split_overlay_switch_keeps_detector(pipeline, bus_frames):
    """分割 ↔ 重複 では検出器を作り直さない（人物番号も保つ）．1 人に戻すと作り直す."""
    pipe = pipeline(MODE_MULTI)
    pipe.tile_aspects = {2: 1.1}
    pipe.process(bus_frames[0], 0)
    impl = pipe.detector._impl
    assert impl is not None
    pipe.set_mode(MODE_OVERLAY)
    assert pipe.detector._impl is impl
    pipe.set_mode(MODE_MULTI)
    assert pipe.detector._impl is impl
    pipe.set_mode(MODE_SINGLE)
    assert pipe.detector._impl is None


def test_split_mode_tiles(pipeline, bus_frames):
    pipe = pipeline(MODE_MULTI)
    pipe.tile_aspects = {c: 0.8 for c in range(2, 7)}
    for i, f in enumerate(bus_frames[:6]):
        res = pipe.process(f, i * 33)
    ppl = res.frame.numbered_people()
    assert len(ppl) >= 2
    assert [p.slot for p in ppl] == sorted({p.slot for p in ppl}) and ppl[0].slot == 1
    assert [t.slot for t in res.tiles] == [p.slot for p in ppl if p.bbox is not None]
    assert all(t.image is not None and t.image.shape[0] == 360 for t in res.tiles)
    assert set(res.slot_metrics) == {p.slot for p in ppl}


def test_overlay_record_and_playback_match(pipeline, bus_frames, tmp_path):
    """重複モードの処理と録画．指標は正規化（肩幅単位）で，再生用の読み込み（動画の縦横比）とライブが一致する."""
    pipe = pipeline(MODE_MULTI)
    pipe.tile_aspects = {2: 1.1}
    pipe.process(bus_frames[0], 0)
    pipe.set_mode(MODE_OVERLAY)
    pipe.start_recording(tmp_path, "ovl", True)
    res = None
    for i, f in enumerate(bus_frames):
        res = pipe.process(f, i * 33)
    rec = pipe.stop_recording()
    assert res.overlay is not None and res.overlay.image.shape[0] == 480
    assert res.tiles and all(t.image is None for t in res.tiles)        # 全体映像の枠だけ
    assert len(res.overlay.notes) == len(res.frame.numbered_people()) - 1
    for s, m in res.slot_metrics.items():
        for k in ("leftWristX", "rightWristX", "leftWristY", "rightWristY"):
            if k in m:
                assert -4 < m[k] < 4, (s, k, m[k])
    track = PeopleTrack.load_for_video(rec.overlay_url)
    assert track is not None and abs(track.aspect - 1280 / 720) < 1e-3
    assert len(track) == rec.frame_count == len(bus_frames)
    last = len(track) - 1
    compared = 0
    for s in track.slot_values:
        live = res.slot_metrics.get(s, {})
        for k in ("leftWristX", "rightWristY", "leftForearmAngle", "leftWristSpeed"):
            v = track.slot_values[s][k][last]
            if k in live and np.isfinite(live[k]):
                assert abs(v - live[k]) < 1e-3, (s, k, v, live[k])
                compared += 1
    assert compared > 0
    # reference を変えると重ね合わせの基準が変わる
    pipe.reference_slot = 2
    assert pipe.process(bus_frames[-1], 999).overlay.reference == 2


def test_overlay_mode_in_window(make_window, pipeline, bus_frames, qapp):
    """本物の結果を画面に渡す（重複 → 分割 → 1 人）．ウィンドウ自体はモデルを読まない."""
    pipe = pipeline(MODE_OVERLAY)
    for i, f in enumerate(bus_frames[:4]):
        res = pipe.process(f, i * 33)
    pipe.set_mode(MODE_MULTI)
    res_multi = pipe.process(bus_frames[5], 165)
    w = make_window()
    w._on_mode_changed(MODE_OVERLAY)
    w._on_result(res)
    pump(qapp, 0.05)
    assert w.video.tile_count == 2 and w.slot_combo.isVisible()
    assert "肩幅" in w.graph_panel.widgets["wristX"].title_label.text()
    w.slot_combo.setCurrentIndex(1)
    assert w.wt.worker.pipeline.reference_slot == 2
    w._on_mode_changed(MODE_MULTI)
    w._on_result(res_multi)
    assert w.video.tile_count == 1 + max(p.slot for p in res_multi.frame.numbered_people())


@pytest.mark.parametrize("start_mode", [MODE_SINGLE, MODE_MULTI, MODE_OVERLAY])
def test_mode_switch_in_window(make_window, qapp, start_mode):
    """前回のモードで起動し（複数人なら起動時に切り替える），人数を切り替えても選択が押せなくならない（本物のワーカー）."""
    pytest.importorskip("ultralytics")
    w = make_window({"personMode": start_mode}, real_models=True)

    def settled():
        return w.worker_ready and not w.switching_mode

    assert pump(qapp, until=settled, timeout=120)
    assert w.person_mode == start_mode and w.person_combo.isEnabled()
    assert w.person_combo.currentData() == start_mode
    for idx in (0, 1, 2, 0):
        w.person_combo.setCurrentIndex(idx)
        target = w.person_combo.itemData(idx)
        if target != w.person_mode:
            assert not w.person_combo.isEnabled()          # 切り替え中は押せない
        assert pump(qapp, until=lambda: settled() and w.person_mode == target, timeout=120)
        assert w.person_combo.isEnabled()
        assert w.wt.worker.pipeline.mode == target
        assert "推論エラー" not in w.status_label.text()


def test_fixture_detected_cases_still_match(fixture_detected):
    """照合データの bus.jpg の検出のケースを今のモデルで作り直しても，人数・番号と正規化した姿勢がほぼ同じ
    （モデルや検出の手順が変わったら照合データを作り直す合図）."""
    fresh, stored = fixture_detected
    assert len(fresh) == len(stored)
    for fr, st in zip(fresh, stored):
        assert [p.slot for p in fr] == [e["input"]["slot"] for e in st["people"]]
        for p, e in zip(fr, st["people"]):
            n = N.normalize(p, 1280 / 720)
            exp = np.asarray(e["normalized"]["pose"]) if e["normalized"] else None
            assert (n is None) == (exp is None)
            if n is not None:
                vis = exp[:, 2] > 0.5
                assert np.abs(n.pose[vis, :2] - exp[vis, :2]).max() < 0.1


@pytest.fixture
def fixture_detected():
    pytest.importorskip("ultralytics")
    mod = load_fixture_script()
    with open(REPO / "fixtures" / "normalize_cases.json", encoding="utf-8") as f:
        cases = json.load(f)["cases"]
    return mod.detected(), cases[2:]
