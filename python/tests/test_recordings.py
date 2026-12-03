"""ユーザーの録画（~/Documents/MotionLandmarker/results_data/video_raw/）を使うテスト（無ければ skip）．
録画は読むだけで，短く切り出した動画と出力はすべて tmp_path に書く."""
from __future__ import annotations

import json

import pytest

from motionlandmarker.__main__ import main
from motionlandmarker.detectors import MODE_MULTI, MODE_SINGLE
from motionlandmarker.pipeline import Pipeline
from motionlandmarker.timeline import DepthTrack, PeopleTrack, Timeline

from conftest import cut_clip, pump, read_frames, recording

pytestmark = [pytest.mark.recordings, pytest.mark.models]

SINGLE = "live_20260905_214533_raw.mp4"     # 1 人
MULTI = "LISTEN2_raw.mp4"                   # 複数人


@pytest.fixture(scope="module")
def single_clip(tmp_path_factory):
    return cut_clip(recording(SINGLE), tmp_path_factory.mktemp("src") / "single_clip.mp4", 300, 40)


@pytest.fixture(scope="module")
def multi_clip(tmp_path_factory):
    return cut_clip(recording(MULTI), tmp_path_factory.mktemp("src") / "multi_clip.mp4", 300, 30)


def test_import_single(single_clip, tmp_path, capsys):
    """1 人モードの動画の処理（深度なし）：CSV / JSON / 動画 3 種．_depth.json は書かない."""
    out = tmp_path / "out"
    assert main(["import", str(single_clip), str(out)]) == 0
    assert "frames=" in capsys.readouterr().out
    pose = json.loads((out / "json" / "single_clip" / "single_clip_pose.json").read_text(encoding="utf-8"))
    assert len(pose) == 39                          # 先頭フレームは記録に含めない
    assert sum(r["landmarks"] is not None for r in pose) > len(pose) * 0.8
    assert not (out / "json" / "single_clip" / "single_clip_depth.json").exists()
    for v in ("raw", "overlay", "skeleton"):
        assert (out / f"video_{v}" / f"single_clip_{v}.mp4").exists()
    tl = Timeline.load_for_video(out / "video_overlay" / "single_clip_overlay.mp4")
    assert len(tl) == len(pose)


def test_import_multi(multi_clip, tmp_path):
    pytest.importorskip("ultralytics")
    out = tmp_path / "out"
    assert main(["import", str(multi_clip), str(out), "--multi"]) == 0
    track = PeopleTrack.load_for_video(out / "video_overlay" / "multi_clip_overlay.mp4")
    assert track is not None and len(track) == 29
    assert 1 in track.slot_values
    assert min(track.slot_values) == 1          # 番号は 1 から振り直す（ライブの番号を持ち込まない）


@pytest.mark.depth
def test_import_single_depth_and_playback(single_clip, tmp_path, make_window, qapp):
    """1 人モード＋深度：{stem}_depth.json が pose.json と同じフレームで書かれ，再生とライブで距離のバッジが出る．
    深度なしで同じ名前を処理し直すと古い _depth.json は消える."""
    pytest.importorskip("depth_pro_2")
    out = tmp_path / "out"
    assert main(["import", str(single_clip), str(out), "--depth"]) == 0
    dj = out / "json" / "single_clip" / "single_clip_depth.json"
    rows = json.loads(dj.read_text(encoding="utf-8"))
    pose = json.loads((out / "json" / "single_clip" / "single_clip_pose.json").read_text(encoding="utf-8"))
    assert len(rows) == len(pose)
    assert [r["frame"] for r in rows] == [p["frame"] for p in pose]
    assert [r["timestamp_ms"] for r in rows] == [p["timestamp_ms"] for p in pose]
    assert sum("distance_m" in r for r in rows) > len(rows) * 0.8
    assert all(0.3 < r["distance_m"] < 20 for r in rows if "distance_m" in r)
    assert all(0.2 <= r["shoulder_m"] <= 0.7 for r in rows if "shoulder_m" in r)
    assert DepthTrack.load_for_video(out / "video_overlay" / "single_clip_overlay.mp4").at(10)[0] == rows[10].get("distance_m")

    # ライブ：1 人モード＋深度の結果
    pipe = Pipeline(MODE_SINGLE)
    pipe.set_depth(True)
    pipe.depth_sync = True
    try:
        for i, f in enumerate(read_frames(single_clip, 0, 3)):
            res = pipe.process(f, i * 40)
    finally:
        pipe.close()
    assert res.frame.person.distance_m is not None

    w = make_window(size=(1400, 900))
    w._start_playback(out / "video_overlay" / "single_clip_overlay.mp4")
    w.playback.pause()
    k = next(i for i, r in enumerate(rows) if i >= 10 and "distance_m" in r)
    w.playback.seek(k)
    pump(qapp, 0.05)
    assert w.video.badge_depth and f"{rows[k]['distance_m']:.1f} m" in w.video.badge_depth
    w._stop_playback()
    pump(qapp, 0.05)
    assert w.video.badge_depth is None
    w.depth_check.setChecked(True)
    w._on_result(res)
    assert w.video.badge_depth and "距離" in w.video.badge_depth
    assert w.video.tile_count == 2                  # 映像＋深度の画像
    w.depth_check.setChecked(False)
    assert w.video.badge_depth is None

    # 深度なしで同じ名前を処理し直す
    assert main(["import", str(single_clip), str(out)]) == 0
    assert not dj.exists()


@pytest.mark.depth
def test_multi_depth_distances(multi_clip, make_window, qapp):
    """複数人の録画で深度をオンにすると人物ごとの距離が取れ，タイルの見出しに出る."""
    pytest.importorskip("ultralytics")
    pytest.importorskip("depth_pro_2")
    pipe = Pipeline(MODE_MULTI)
    pipe.set_depth(True)
    pipe.depth_sync = True
    try:
        for i, f in enumerate(read_frames(multi_clip, 0, 3)):
            res = pipe.process(f, i * 33)
    finally:
        pipe.close()
    ppl = res.frame.numbered_people()
    assert ppl and all(p.distance_m is not None for p in ppl), [p.distance_m for p in ppl]
    w = make_window()
    w._on_mode_changed(MODE_MULTI)
    w._on_result(res)
    pump(qapp, 0.05)
    assert w.video._distances == {p.slot: p.distance_m for p in ppl}
