#!/bin/bash
# 測定用の固定クリップを録画から作る（再エンコードは決定的な設定：libx264 を 1 スレッド，B フレームなし，
# メタデータなし，bitexact）．録画は読むだけ．出力はリポジトリの外（既定 $CLAUDE_JOB_DIR/bench/clips）．
#
#   bench/make_clips.sh [出力先]          作る（既にあれば作らずに sha256 を確かめる）
#   FORCE=1 bench/make_clips.sh [出力先]  作り直す
#
# 出力：<出力先>/{live,listen2,far5,far5_full}.mp4，<出力先>/manifest.txt（生成コマンド・ffmpeg の版・フレーム数・sha256）
# B フレームを使わないのは，編集リスト（先頭の空の編集）で OpenCV と AVFoundation のフレーム数・時刻がずれないようにするため．
set -euo pipefail

SRC="${ML_BENCH_VIDEO_RAW:-$HOME/Documents/MotionLandmarker/results_data/video_raw}"
OUT="${1:-${CLAUDE_JOB_DIR:?出力先を引数か CLAUDE_JOB_DIR で指定してください}/bench/clips}"
mkdir -p "$OUT"
MANIFEST="$OUT/manifest.txt"

# クリップの定義は録画のファイル名を含むので，リポジトリに入れない設定ファイル（既定 bench/clips.local.conf，
# ML_BENCH_CLIPS で変更可）に 1 行 1 本で書く：名前|元の動画のファイル名|開始（秒）|フレーム数（空なら全部）|説明
# 名前は live（1 人），listen2（複数人），far5（遠い複数人），far5_full（far5 の全長，長時間のメモリ用）．
# 例は bench/clips.example.conf．
CONF="${ML_BENCH_CLIPS:-$(dirname "$0")/clips.local.conf}"
if [ ! -f "$CONF" ]; then
  echo "クリップの定義がありません：$CONF（bench/clips.example.conf を写して元の動画のファイル名を書いてください）" >&2
  exit 2
fi
CLIPS=()
while IFS= read -r line; do
  case "$line" in ''|'#'*) continue;; esac
  CLIPS+=("$line")
done < "$CONF"

encode() {  # 出力 元 開始 フレーム数
  local frames=()
  if [ -n "$4" ]; then frames=(-frames:v "$4"); fi
  local cmd=(ffmpeg -nostdin -hide_banner -v error -y -i "$2" -ss "$3" ${frames[@]+"${frames[@]}"}
    -map 0:v:0 -an -sn -dn -map_metadata -1 -map_chapters -1
    -c:v libx264 -preset medium -crf 16 -bf 0 -g 60 -pix_fmt yuv420p -threads 1
    -fflags +bitexact -flags:v +bitexact -movflags +faststart "$1")
  echo "${cmd[*]}"
  "${cmd[@]}"
}

count_frames() {
  ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$1"
}

if [ "${FORCE:-0}" != 1 ] && [ -f "$MANIFEST" ]; then
  # 既にある：sha256 を確かめるだけ
  status=0
  while IFS='|' read -r name sha; do
    actual=$(shasum -a 256 "$OUT/$name.mp4" | cut -d' ' -f1)
    if [ "$actual" = "$sha" ]; then echo "ok   $name.mp4"; else echo "DIFF $name.mp4 ($actual != $sha)"; status=1; fi
  done < <(grep '^sha256|' "$MANIFEST" | cut -d'|' -f2-)
  exit $status
fi

{
  echo "# 生成：$(date '+%Y-%m-%d %H:%M:%S')"
  echo "# $(ffmpeg -version | head -1)"
  echo "# 元：$SRC"
} > "$MANIFEST.tmp"
for spec in "${CLIPS[@]}"; do
  IFS='|' read -r name src start frames note <<< "$spec"
  echo "== $name: $note"
  cmd=$(encode "$OUT/$name.mp4" "$SRC/$src" "$start" "$frames")
  n=$(count_frames "$OUT/$name.mp4")
  info=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate -of csv=p=0 "$OUT/$name.mp4")
  echo "   $n frames ($info)"
  {
    echo "clip|$name|$src|start=$start|frames=$n|$info|$note"
    echo "cmd|$name|$cmd"
  } >> "$MANIFEST.tmp"
done
for spec in "${CLIPS[@]}"; do
  name=${spec%%|*}
  echo "sha256|$name|$(shasum -a 256 "$OUT/$name.mp4" | cut -d' ' -f1)" >> "$MANIFEST.tmp"
done
mv "$MANIFEST.tmp" "$MANIFEST"
cat "$MANIFEST"
