"""Python 版の動画の処理を途中で中止したときの出力の形（run.py special が呼ぶ）.

  python bench/py_cancel.py <repo>/python <clip> <出力先> --after N [--multi] [--depth]

import_video の is_cancelled が N フレーム処理した後に真を返す（GUI の「中止」と同じ経路）．中止しても，それまでに
記録したフレームは書き出して閉じる（importer.import_video）．出力は通常の import と同じ照合（JSON / CSV / 動画）で比べる.
Swift 版の --import には中止の経路が無い（VideoImporter.run の isCancelled は常に偽）ので，コードを変えずには測れない.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg_root")
    ap.add_argument("clip")
    ap.add_argument("out")
    ap.add_argument("--after", type=int, default=100)
    ap.add_argument("--multi", action="store_true")
    ap.add_argument("--depth", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, a.pkg_root)
    import motionlandmarker
    from motionlandmarker.detectors import MODE_MULTI, MODE_SINGLE
    from motionlandmarker.importer import import_video
    from motionlandmarker.pipeline import Pipeline
    assert Path(motionlandmarker.__file__).resolve().is_relative_to(Path(a.pkg_root).resolve()), motionlandmarker.__file__
    pipe = Pipeline(MODE_MULTI if a.multi else MODE_SINGLE)
    pipe.set_depth(a.depth)
    done = [0]

    def progress(n, total):
        done[0] = n
        if n % 50 == 0:
            print(f"{n}/{total}", flush=True)
    try:
        r = import_video(Path(a.clip), Path(a.out), pipe, multi_person=a.multi, progress=progress,
                         is_cancelled=lambda: done[0] >= a.after)
    finally:
        pipe.close()
    print(f"imported stem={r.stem} frames={r.frame_count} skipped={r.skipped_video_frames} cancelled_after={a.after}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
