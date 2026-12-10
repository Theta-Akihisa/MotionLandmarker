"""動画ファイルを読み込み，カメラと同じパイプラインで全フレームを処理して書き出す."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2

from .pipeline import Pipeline
from .recorder import Recorder


def import_video(video: Path, output_root: Path, pipeline: Pipeline, multi_person: bool = False,
                 progress: Callable[[int, int], None] | None = None,
                 is_cancelled: Callable[[], bool] | None = None,
                 on_frame: Callable | None = None,
                 want_display: Callable[[], bool] | None = None) -> Recorder:
    """on_frame は表示用の結果（pipeline.Processed）を受け取る．表示用の画像は on_frame があるときだけ作り，
    want_display があれば，それが真を返したフレームだけ作って on_frame に渡す（表示しないフレームの描画を省く）．
    want_display はフレームごとに検出の後（描く直前）に呼ぶ（Pipeline.process の render）．
    中止（is_cancelled）したときは，それまでに記録したフレームを書き出して返す．
    1 フレームも記録できなかったとき（読み出せない動画，記録が始まる前の中止）と途中で失敗したときは RuntimeError 等を送出する．
    途中で失敗したときも録画は止める（後から処理するライブ映像が同じ録画に混ざらないように）."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"動画を開けません: {video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pipeline.fps_hint = fps
    pipeline.reset_tracking()   # ライブで振った人物番号・追跡を持ち込まない
    pipeline.depth_sync = True  # 深度推定を使うなら毎フレームその場で推定する（カメラ映像のように間引かない）
    stem = Path(video).stem
    sent = 0
    recorder_started = False
    cancelled = False
    try:
        while True:
            if is_cancelled is not None and is_cancelled():
                cancelled = True
                break
            ok, frame = cap.read()
            if not ok:
                break
            pos = cap.get(cv2.CAP_PROP_POS_MSEC)
            ts = int(round(pos)) if pos and pos > 0 else int(sent * 1000.0 / fps)
            render = False if on_frame is None else (True if want_display is None else want_display)
            result = pipeline.process(frame, ts, render=render)
            sent += 1
            if result.recording_error:
                what = "書き出しに失敗しました" if result.recording_stopped is not None else "書き出しを始められません"
                raise RuntimeError(f"{what}: {result.recording_error}")
            if on_frame is not None and result.rendered:
                on_frame(result)
            if not recorder_started:
                # 録画サイズは最初のフレームから決まる（カメラと同じ流れ）．先頭フレームは記録に含めない
                pipeline.start_recording(output_root, stem, multi_person)
                recorder_started = True
            if progress is not None:
                progress(sent, max(total, sent))
    except BaseException:
        pipeline.stop_recording()   # 途中までの書き出しを閉じる
        raise
    finally:
        pipeline.depth_sync = False
        pipeline.release_depth_model()   # 動画用の深度推定のモデルを残さない（ライブは別のモデルを使う）
        cap.release()
        pipeline.reset_tracking()
    r = pipeline.stop_recording()
    if r is not None and r.finish_error:
        raise RuntimeError(f"書き出しを閉じられませんでした（{r.frame_count} フレームまで保存）: {r.finish_error}")
    if r is None or r.frame_count == 0:
        if r is not None:
            r.discard()
        if cancelled:
            raise RuntimeError("中止しました（記録したフレームはありません）")
        if sent == 0:
            raise RuntimeError("動画からフレームを読み出せません")
        raise RuntimeError("記録できるフレームがありません（動画が短すぎます）")
    return r
