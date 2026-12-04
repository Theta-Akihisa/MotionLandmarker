"""画面の部品（offscreen．カメラを開かず，モデルを読まず，ユーザーの設定を使わない）."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPoint

from motionlandmarker import depth as D
from motionlandmarker import metrics as M
from motionlandmarker import renderer
from motionlandmarker.detectors import MODE_MULTI, MODE_OVERLAY, MODE_SINGLE
from motionlandmarker.landmarks import Frame
from motionlandmarker.pipeline import Processed
from motionlandmarker.recorder import Recorder

from _synth import multi_frame, people, place, skeleton
from conftest import pump

ASPECT = 1280 / 720


def _image():
    return np.full((720, 1280, 3), 60, np.uint8)


def _multi_result(mode: int, reference: int = 1) -> Processed:
    ppl = people(2, aspect=ASPECT)
    fr = multi_frame(ppl, 0)
    sm = {p.slot: M.compute(Frame(0, p), None, aspect=ASPECT) for p in ppl}
    if mode == MODE_OVERLAY:
        tiles = [renderer.Tile(p.slot, p.bbox, None, p.distance_m) for p in ppl]
        overlay = renderer.overlay_view(ppl, ASPECT, reference, 1.1)
    else:
        tiles, overlay = renderer.person_tiles(ppl, _image(), (1280, 720), "overlay", aspect=0.8), None
    return Processed(_image(), fr, M.compute(fr, None), 0, tiles=tiles, overlay=overlay, slot_metrics=sm)


def _center_x(w, widget):
    return widget.mapTo(w, QPoint(0, 0)).x() + widget.width() / 2


# ---------------------------------------------------------------- 人数の選択

def test_person_combo_choices(window):
    w = window
    assert [w.person_combo.itemData(i) for i in range(w.person_combo.count())] == [MODE_SINGLE, MODE_MULTI, MODE_OVERLAY]
    assert w.person_mode == MODE_SINGLE and w.person_combo.isEnabled() and not w.switching_mode


def test_person_combo_disabled_while_switching(window, qapp):
    """切り替え中は人数の選択を押せず，切り替えの完了（または失敗）で戻る．録画中も押せない."""
    w = window
    w._set_mode.disconnect(w.wt.worker.set_mode)      # 本物の切り替え（YOLO の読み込み）はしない
    w.person_combo.setCurrentIndex(1)
    assert w.switching_mode and not w.person_combo.isEnabled()
    w._on_mode_changed(MODE_MULTI)                    # ワーカーからの完了の通知
    assert w.person_mode == MODE_MULTI and not w.switching_mode and w.person_combo.isEnabled()
    w.person_combo.setCurrentIndex(2)
    assert not w.person_combo.isEnabled()
    # ふつうのフレームの失敗では切り替え中のまま（切り替えの完了・失敗は別の通知で来る）
    w._on_worker_failed("フレームの失敗")
    assert w.switching_mode and not w.person_combo.isEnabled()
    # 切り替えの失敗：ワーカーは元のモード（分割）に戻っているので，人数の選択も戻って押せる
    w._on_mode_failed(MODE_MULTI, "テストの失敗")
    assert not w.switching_mode and w.person_combo.isEnabled()
    assert w.person_mode == MODE_MULTI and w.person_combo.currentData() == MODE_MULTI
    assert "テストの失敗" in w.status_label.text()
    w.recording = True
    w._refresh_buttons()
    assert not w.person_combo.isEnabled()
    w.recording = False
    w._refresh_buttons()
    assert w.person_combo.isEnabled()


@pytest.mark.parametrize("start_mode", [MODE_MULTI, MODE_OVERLAY])
def test_start_in_multi_mode_combo_usable(make_window, qapp, start_mode):
    """前回のモードが複数人のまま起動しても，起動時の切り替えが終われば人数の選択を押せる
    （本物のワーカーの切り替えの流れ．検出器はモデルなし）."""
    w = make_window({"personMode": start_mode})
    assert pump(qapp, until=lambda: not w.switching_mode, timeout=30)
    assert w.person_mode == start_mode and w.person_combo.currentData() == start_mode
    assert w.person_combo.isEnabled()
    assert w.wt.worker.pipeline.mode == start_mode
    w.person_combo.setCurrentIndex(0)
    assert pump(qapp, until=lambda: not w.switching_mode and w.person_mode == MODE_SINGLE, timeout=30)
    assert w.person_combo.isEnabled() and w.wt.worker.pipeline.mode == MODE_SINGLE


# ---------------------------------------------------------------- 表示の切り替え（2×2）

def test_style_buttons_2x2(window, qapp):
    w = window
    b = w.style_buttons
    assert list(b) == ["raw", "skeleton", "overlay", "hidden"]
    pos = {k: v.mapTo(w, QPoint(0, 0)) for k, v in b.items()}
    assert pos["raw"].y() == pos["skeleton"].y() < pos["overlay"].y() == pos["hidden"].y()
    assert pos["raw"].x() == pos["overlay"].x() < pos["skeleton"].x() == pos["hidden"].x()
    assert b["overlay"].isChecked() and sum(x.isChecked() for x in b.values()) == 1


def test_style_buttons_switch_live_style(window, qapp, settings_ini):
    from PySide6.QtCore import QSettings
    w = window
    w.style_buttons["skeleton"].click()
    assert w.live_style == "skeleton" and w.wt.worker.pipeline.live_style == "skeleton"
    assert all(cb.isVisible() for cb in w.part_checks.values())
    w.style_buttons["raw"].click()
    assert w.wt.worker.pipeline.live_style == "raw"
    assert not any(cb.isVisible() for cb in w.part_checks.values())     # 生映像では部位を選べない
    w.style_buttons["hidden"].click()
    assert w.video.message and w.video.message.startswith("映像は非表示")
    assert sum(x.isChecked() for x in w.style_buttons.values()) == 1
    w.settings.sync()
    assert QSettings(settings_ini, QSettings.Format.IniFormat).value("liveStyle") == "hidden"


def test_style_choices_restricted(window):
    """再生中は録画に無い種類を押せなくする（_set_style_choices）."""
    w = window
    w._set_style_choices({"raw", "overlay"}, "raw")
    assert [k for k, v in w.style_buttons.items() if v.isEnabled()] == ["raw", "overlay"]
    assert w.style_buttons["raw"].isChecked() and not w.style_buttons["overlay"].isChecked()


# ---------------------------------------------------------------- Record / Play の位置

@pytest.mark.parametrize("width", [1200, 1600, 2200])
def test_record_play_centered(window, qapp, width):
    w = window
    w.resize(width, 1000)
    pump(qapp, 0.1)
    center = (w.btn_record.mapTo(w, QPoint(0, 0)).x() + w.btn_playrec.mapTo(w, QPoint(0, 0)).x()
              + w.btn_playrec.width()) / 2
    assert abs(center - w.width() / 2) <= 3, (center, w.width())


@pytest.mark.parametrize("step", [-3, 0, 4])
def test_record_play_centered_after_scale(window, qapp, step):
    w = window
    w._apply_scale(step)
    pump(qapp, 0.1)
    w.resize(max(w.minimumSizeHint().width(), 1600), 1000)
    pump(qapp, 0.1)
    center = (w.btn_record.mapTo(w, QPoint(0, 0)).x() + w.btn_playrec.mapTo(w, QPoint(0, 0)).x()
              + w.btn_playrec.width()) / 2
    assert abs(center - w.width() / 2) <= 3, (step, center, w.width())
    assert w.left_controls.width() == w.right_buttons.width()


# ---------------------------------------------------------------- 複数人の表示とグラフ

def test_overlay_mode_view_and_graph(window, qapp):
    w = window
    assert w.graph_panel.widgets["wristX"].title_label.text() == "手首 x"
    assert not w.slot_combo.isVisible()
    w._on_mode_changed(MODE_OVERLAY)
    w._on_result(_multi_result(MODE_OVERLAY))
    pump(qapp, 0.05)
    assert w.video.tile_count == 2 and w.slot_combo.isVisible()
    for cid in ("wristX", "wristY", "wristSpeed"):
        assert "肩幅" in w.graph_panel.widgets[cid].title_label.text()
    assert w.graph_panel.widgets["head"].title_label.text() == M.CHARTS[0].title      # 角度は正規化しない
    w.slot_combo.setCurrentIndex(1)
    assert w.wt.worker.pipeline.reference_slot == 2
    # 人物番号ごとの履歴に積まれる
    assert np.isfinite(w.slot_histories[2].values["leftWristX"][-1])
    w._on_mode_changed(MODE_MULTI)
    w._on_result(_multi_result(MODE_MULTI))
    assert w.video.tile_count == 3                    # 全体映像＋2 人
    w._on_mode_changed(MODE_SINGLE)
    pump(qapp, 0.05)
    assert w.graph_panel.widgets["wristX"].title_label.text() == "手首 x" and not w.slot_combo.isVisible()


def test_chart_titles_and_ranges():
    by_id = {c.id: c for c in M.CHARTS}
    assert by_id["wristX"].title_for(True) == "手首 x [肩幅]"
    assert by_id["wristX"].title_for(False) == "手首 x"
    assert by_id["wristX"].y_range_for(True) == (-3.0, 3.0) and by_id["wristX"].y_range_for(False) == (0.0, 1.0)
    assert by_id["head"].title_for(True) == by_id["head"].title
    assert by_id["armWristSpeed"].title_for(True) == "手首 速度 [肩幅/s]"


# ---------------------------------------------------------------- 深度（研究用）のチェックと 1 人モードの深度の画像

def test_depth_check_follows_availability(make_window):
    w = make_window({"depthAssist": "true"})
    reason = D.unavailable_reason()
    assert w.depth_check.isEnabled() == (reason is None)
    assert w.depth_check.isChecked() == (reason is None)                 # 前回オンなら（使えるときだけ）オン
    assert w.wt.worker.pipeline.depth_enabled == (reason is None)
    w.depth_check.setChecked(False)
    assert not w.wt.worker.pipeline.depth_enabled


@pytest.mark.parametrize("value", ["off", "0"])
def test_depth_check_disabled_by_ml_depth(make_window, monkeypatch, value):
    """ML_DEPTH=off なら前回オンにしていてもチェックは押せず，パイプラインもオンにならない."""
    monkeypatch.setenv("ML_DEPTH", value)
    w = make_window({"depthAssist": "true"})
    assert not w.depth_check.isEnabled() and not w.depth_check.isChecked()
    assert not w.wt.worker.pipeline.depth_enabled
    assert "ML_DEPTH" in w.depth_check.toolTip() or "ML_DEPTH" in D.unavailable_reason()
    w.wt.worker.pipeline.set_depth(True)
    assert not w.wt.worker.pipeline.depth_enabled


def test_depth_check_toggles_pipeline(window):
    w = window
    if D.unavailable_reason() is not None:
        pytest.skip(f"深度推定を使えない環境: {D.unavailable_reason()}")
    w.depth_check.setChecked(True)
    assert w.wt.worker.pipeline.depth_enabled        # フラグだけ（フレームを送らないのでモデルは読まない）
    w.depth_check.setChecked(False)
    assert not w.wt.worker.pipeline.depth_enabled


def test_single_depth_view_and_badge(window, qapp, monkeypatch):
    """1 人モードで深度の画像があれば映像の右に出し（2 マス），距離と肩幅のバッジを出す．オフで消える."""
    w = window
    pipe = w.wt.worker.pipeline
    monkeypatch.setattr(pipe, "depth_enabled", True)
    base, hand, face = skeleton(2)
    p = place(base, hand, face, scale=0.5, off=(0.9, 0.3, 0.0))
    p.distance_m, p.shoulder_m = 2.34, 0.41
    d = np.tile(np.linspace(1.0, 6.0, 64, dtype=np.float32), (36, 1))
    res = Processed(_image(), Frame(0, p), {}, 0, depth_view=D.colorize(D.DepthMap(d, 50.0, 0)))
    w._on_result(res)
    assert w.video.tile_count == 2 and w.video._depth_view[1].startswith("深度（近")
    assert w.video.badge_depth == "距離 2.3 m・肩幅 0.41 m"
    w._on_result(Processed(_image(), Frame(0, p), {}, 0, depth_view=D.DepthView(None)))
    assert w.video.tile_count == 2                    # 推定中もマスを出す
    w._on_depth_toggled(False)
    assert w.video.badge_depth is None
    w._on_result(Processed(_image(), Frame(0, p), {}, 0))
    assert w.video.tile_count == 1
    # 複数人モードでは 1 人のバッジを出さない
    monkeypatch.setattr(pipe, "depth_enabled", True)
    w._on_mode_changed(MODE_MULTI)
    w._on_result(_multi_result(MODE_MULTI))
    assert w.video.badge_depth is None


# ---------------------------------------------------------------- 再生（tmp に書いた合成の録画）

def _write_recording(root, stem, frames, multi, depth_on):
    r = Recorder(root, stem, (320, 180), 30.0, multi_person=multi)
    r.depth_on = depth_on
    for f in frames:
        r.append(f, np.full((180, 320, 3), 40, np.uint8), {})
    r.finish()
    return r


def test_playback_single_depth_badge(window, qapp, tmp_path):
    w = window
    base, hand, face = skeleton(4)
    frames = []
    for i in range(12):
        p = place(base, hand, face, scale=0.5, off=(0.9, 0.3, 0.0))
        p.distance_m, p.shoulder_m = 1.0 + 0.1 * i, 0.4
        frames.append(Frame(i * 33, p))
    r = _write_recording(tmp_path / "rec", "single", frames, multi=False, depth_on=True)
    w._start_playback(r.overlay_url)
    w.playback.pause()
    w.playback.seek(10)
    pump(qapp, 0.05)
    assert w.playback.depth is not None
    assert w.video.badge_depth == "距離 2.0 m・肩幅 0.40 m"
    assert w.btn_playrec.text().endswith("Live")
    assert not w.slot_combo.isVisible()
    w._stop_playback()
    pump(qapp, 0.05)
    assert w.video.badge_depth is None and w.btn_playrec.text().endswith("Play")
    assert not w.camera.is_running                    # カメラは開いていない


def test_playback_multi_shows_slot_selector(window, qapp, tmp_path):
    w = window
    frames = [multi_frame(people(2, aspect=320 / 180, t=i), i * 33) for i in range(8)]
    r = _write_recording(tmp_path / "rec", "multi", frames, multi=True, depth_on=False)
    w._start_playback(r.overlay_url)
    w.playback.pause()
    w.playback.seek(3)
    pump(qapp, 0.05)
    assert w.playback.people is not None and w.playback.depth is None
    assert w.slot_combo.isVisible() and "肩幅" in w.graph_panel.widgets["wristX"].title_label.text()
    w._stop_playback()
    pump(qapp, 0.05)
    assert not w.slot_combo.isVisible()


# ---------------------------------------------------------------- 設定の型

def test_settings_of_unexpected_type_fall_back_to_defaults(make_window, monkeypatch, tmp_path, settings_ini):
    """INI でカンマを含む値（リストとして読まれる）や想定外の値でも起動し，既定値を使う."""
    import motionlandmarker.gui.main_window as mw
    default_root = tmp_path / "default_results"
    monkeypatch.setattr(mw, "default_output_root", lambda: default_root)     # ユーザーの保存先を使わない
    w = make_window({"outputRoot": ["a", "b"], "liveStyle": ["skeleton", "raw"], "metricMode": ["upperBody", "x"],
                     "personMode": [1, 2], "uiScaleStep": "big", "columnWidth": ["1", "2"]})
    # INI に「a, b」と書かれ，リストとして読まれる値で確かめている
    assert "outputRoot=a, b" in open(settings_ini, encoding="utf-8").read()
    assert isinstance(w.settings.value("outputRoot"), list) and isinstance(w.settings.value("metricMode"), list)
    assert w.output_root == default_root
    assert w.live_style == "overlay" and w.style_buttons["overlay"].isChecked()
    assert w.metric_mode == "upperBody"
    assert w.person_mode == MODE_SINGLE


def test_settings_strings_are_used(make_window, tmp_path):
    root = tmp_path / "mine"
    w = make_window({"outputRoot": str(root), "liveStyle": "skeleton", "metricMode": "arm"})
    assert w.output_root == root and w.live_style == "skeleton" and w.metric_mode == "arm"


# ---------------------------------------------------------------- 録画の失敗の表示

def test_recording_stopped_by_write_error(window, tmp_path):
    w = window
    r = _write_recording(tmp_path / "rec", "failed", [Frame(i * 33) for i in range(3)], multi=False, depth_on=False)
    w.recording = True
    w._on_result(Processed(_image(), Frame(0), {}, 0, recording_error="OSError: 容量不足", recording_stopped=r))
    assert not w.recording and w.btn_record.text().endswith("Record")
    assert "録画を止めました" in w.msg_label.text() and "3 フレーム" in w.msg_label.text()
    assert "容量不足" in w.msg_label.text() and w.last_overlay == r.overlay_url


def test_recording_start_error_not_overwritten_by_stop(window):
    """Record の直後に Stop を押し，その後に開始の失敗が届いても，保存の完了の通知で理由を消さない."""
    w = window
    w._stop_recording.disconnect(w.wt.worker.stop_recording)
    w.recording = True
    w._toggle_recording()                       # Stop
    assert w.saving_recording and not w.recording
    w._on_result(Processed(_image(), Frame(0), {}, 0, recording_error="OSError: 開けません"))
    w._on_recording_stopped(None, "")
    assert "録画を開始できません" in w.msg_label.text() and "開けません" in w.msg_label.text()
    assert not w.saving_recording



@pytest.mark.parametrize("key", ["videoHeight", "columnWidth"])
def test_huge_size_setting_does_not_crash(make_window, key):
    """手で書き換えた極端な値（2^31 以上）でも起動できる（範囲に丸める）."""
    w = make_window({key: "99999999999"})
    assert w.isVisible()


def test_broken_symlink_in_output_does_not_crash(make_window, settings_ini, tmp_path):
    """保存先の video_overlay にリンク切れの mp4 があっても起動でき，最後の録画の候補から外す."""
    from PySide6.QtCore import QSettings
    root = QSettings(settings_ini, QSettings.Format.IniFormat).value("outputRoot")
    d = Path(root) / "video_overlay"
    d.mkdir(parents=True, exist_ok=True)
    (d / "gone_overlay.mp4").symlink_to(tmp_path / "missing.mp4")
    w = make_window()
    assert w.isVisible() and w.last_overlay is None


def test_stop_without_frames_tells_nothing_was_recorded(window, qapp):
    """フレームが届かないまま Record → Stop したら，何も保存していないことを知らせる."""
    w = window
    w._on_recording_stopped(None, "")
    assert "記録したフレームがありません" in w.msg_label.text()


def test_output_folder_locked_while_importing(window):
    """動画の処理中は保存先を変えられない（処理は開始時の保存先へ書き出す）."""
    w = window
    w.importing = True
    w._refresh_buttons()
    assert not w.btn_outdir.isEnabled()
    w.importing = False
    w._refresh_buttons()
    assert w.btn_outdir.isEnabled()


def test_ctrl_r_still_works_after_recording(window, qapp):
    """Record / Stop でボタンの文字を変えても Ctrl+R（⌘R）が効き続ける（ボタンの setText はボタンのショートカットを消す）."""
    from PySide6.QtGui import QKeySequence, QShortcut
    w = window
    shortcuts = [s for s in w.findChildren(QShortcut) if s.key() == QKeySequence("Ctrl+R")]
    assert len(shortcuts) == 1
    calls = []
    w._toggle_recording = lambda: calls.append(1)   # 録画そのものは始めない（ショートカットの配線だけを見る）
    w.btn_record.setText("⏹\nStop")
    w.btn_record.setText("⏺\nRecord")
    shortcuts[0].activated.emit()
    assert calls == [1]


def test_pause_updates_play_button(window, qapp):
    """一時停止すると再生バーのボタンが ▶ に戻る（Space・ボタン・シークバーを押したとき）."""
    w = window
    w.playback.url = Path("dummy.mp4")
    w.playback.cap = object()
    w.playback.playing = True
    w._on_playback_tick = lambda: w.btn_play.setText("⏸" if w.playback.playing else "▶")
    w._pause_playback()
    assert w.btn_play.text() == "▶"
    w.playback.url = None
    w.playback.cap = None


def test_camera_switch_resets_depth_focal(window):
    """別のカメラに切り替えたら深度推定の焦点距離を捨てさせる（同じカメラを選び直しただけなら捨てない）."""
    w = window

    class Dev:
        def __init__(self, i): self._i = i
        def id(self): return self._i
        def description(self): return f"cam{self._i}"

    calls = []
    w.wt.worker.pipeline.reset_depth_focal = lambda: calls.append(1)
    w.camera.select = lambda d: None        # 本物のカメラは開かない
    w._devices = [Dev(b"a"), Dev(b"b")]
    w._selected_camera_id = None
    w._on_camera_selected(0)
    w._on_camera_selected(0)
    assert calls == []
    w._on_camera_selected(1)
    assert calls == [1]


class _Dev:
    def __init__(self, i): self._i = i
    def id(self): return self._i
    def description(self): return f"cam{self._i!r}"


class _FakeCamera:
    """Camera の偽物（select / resume / stop を記録する．本物のカメラは開かない）."""

    def __init__(self):
        self.log = []

    def select(self, d):
        self.log.append(("select", d.id()))

    def resume(self):
        self.log.append(("resume",))

    def stop(self):
        self.log.append(("stop",))


def _with_devices(monkeypatch, w, devices):
    import motionlandmarker.gui.main_window as mw
    monkeypatch.setattr(mw.Camera, "devices", staticmethod(lambda: list(devices)))
    w._refresh_cameras()


def test_device_list_change_does_not_reopen_same_camera(window, monkeypatch):
    """カメラの一覧が変わっても（別のカメラの抜き差し），選んでいるカメラが同じなら開き直さない（録画中に作り直さない）．
    選んでいたカメラが外されて同じ id で挿し直されたら開き直す."""
    w = window
    cam = _FakeCamera()
    monkeypatch.setattr(w, "camera", cam)
    a, b = _Dev(b"a"), _Dev(b"b")
    _with_devices(monkeypatch, w, [a])
    assert cam.log == [("select", b"a")]
    w.recording = True
    _with_devices(monkeypatch, w, [a, b])
    _with_devices(monkeypatch, w, [b, a])
    assert cam.log == [("select", b"a")] and w.camera_combo.currentData() == b"a"
    w.recording = False
    _with_devices(monkeypatch, w, [])
    assert w.video.message == "カメラが見つかりません"
    _with_devices(monkeypatch, w, [a])
    assert cam.log == [("select", b"a"), ("select", b"a")]
    _with_devices(monkeypatch, w, [b])                  # 開いていたカメラが外され，別のカメラだけになった
    assert cam.log[-1] == ("select", b"b")
    _with_devices(monkeypatch, w, [])


def test_camera_error_reopens_same_camera_on_next_change(window, monkeypatch):
    """開いているカメラがエラーで止まったら，一覧が変わったとき・選び直したときに同じカメラでも開き直す."""
    w = window
    cam = _FakeCamera()
    monkeypatch.setattr(w, "camera", cam)
    a, b = _Dev(b"a"), _Dev(b"b")
    _with_devices(monkeypatch, w, [a])
    w._on_camera_error("busy")
    _with_devices(monkeypatch, w, [a, b])               # 一覧の変化（スリープ復帰など）
    assert cam.log == [("select", b"a"), ("select", b"a")]
    _with_devices(monkeypatch, w, [a])                  # 開き直した後は，一覧が変わっても開き直さない
    assert cam.log == [("select", b"a"), ("select", b"a")]
    w._on_camera_error("busy")
    w._on_camera_selected(0)                            # 同じカメラを選び直した
    assert cam.log[-1] == ("select", b"a") and len(cam.log) == 3
    _with_devices(monkeypatch, w, [])


@pytest.mark.parametrize("busy", ["playback", "import"])
def test_camera_not_started_while_playing_or_importing(window, monkeypatch, busy):
    """再生中・動画の処理中はカメラの一覧が変わっても・別のカメラを選んでもカメラを動かさず，表示も変えない．
    選んだカメラはライブに戻ったときに開く（同じカメラのままなら止めたものを動かすだけ）."""
    w = window
    cam = _FakeCamera()
    monkeypatch.setattr(w, "camera", cam)
    monkeypatch.setattr(w.wt.worker.pipeline, "reset_depth_focal", lambda: None)
    a, b = _Dev(b"a"), _Dev(b"b")
    _with_devices(monkeypatch, w, [a])
    cam.log.clear()
    if busy == "playback":
        monkeypatch.setattr(w.playback, "url", Path("/tmp/x_overlay.mp4"))
    else:
        w.importing = True
    w.video.message = "映像は非表示（波形のみ再生中）"
    w.video.badge_bl = "cam(a)"
    _with_devices(monkeypatch, w, [a, b])               # 一覧が変わっただけ
    assert cam.log == [] and w.video.message == "映像は非表示（波形のみ再生中）"
    w.camera_combo.setCurrentIndex(1)                   # 別のカメラを選んだ
    _with_devices(monkeypatch, w, [])                   # 全部外された
    _with_devices(monkeypatch, w, [a, b])
    w.camera_combo.setCurrentIndex(1)
    assert cam.log == [] and w.video.message == "映像は非表示（波形のみ再生中）" and w.video.badge_bl == "cam(a)"
    if busy == "playback":
        monkeypatch.setattr(w.playback, "url", None)
        w._resume_camera()
    else:
        w._on_import_finished(None, "失敗")
    assert cam.log == [("select", b"b")] and w.video.badge_bl == _Dev(b"b").description()
    # 同じカメラのままなら，止めていたものを動かすだけ（作り直さない）
    cam.log.clear()
    w.importing = True
    _with_devices(monkeypatch, w, [b, a])
    w._on_import_finished(None, "失敗")
    assert cam.log == [("resume",)]
    _with_devices(monkeypatch, w, [])


def _write_video(path: Path, size: tuple[int, int], frames: int = 5):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, size)
    for _ in range(frames):
        vw.write(np.full((size[1], size[0], 3), 90, np.uint8))
    vw.release()
    assert path.exists()


@pytest.mark.parametrize("name", ["clip_overlay.mp4", "holiday_raw.mp4"])
def test_playback_of_non_recording_with_variant_like_name(window, qapp, tmp_path, name):
    """録画の配置でない動画（名前の末尾が _overlay / _raw）は，その動画そのものを再生する
    （別の動画（../video_overlay/clip_overlay.mp4 など）を開かない．無くても開ける）."""
    w = window
    url = tmp_path / "clips" / name
    _write_video(url, (160, 120))
    _write_video(tmp_path / "video_overlay" / "clip_overlay.mp4", (320, 180))     # 取り違えるとこちらを開く
    w._start_playback(url)
    try:
        assert w.playback.url == url and w.playback.file == url
        assert w.playback.size == (160, 120)
        assert w.playback.timeline is None
    finally:
        w._stop_playback()
        pump(qapp, 0.05)
