#!/bin/bash
# 特殊な動画の小さな照合セットを，make_clips.sh のクリップ（live / listen2）から作る（生成コマンドを残す）．
#
#   bench/make_special.sh [出力先]           作る（既にあれば作らずに sha256 を確かめる）
#   FORCE=1 bench/make_special.sh [出力先]   作り直す
#
# 出力：<出力先>/<名前>.{mp4,mov}，<出力先>/manifest.txt（生成コマンド・ffmpeg の版・フレーム数・sha256）．既定の出力先は
# $CLAUDE_JOB_DIR/bench/special（クリップは $CLAUDE_JOB_DIR/bench/clips）．
# ffmpeg は 1 スレッド・bitexact．空の編集は AVMutableMovie（bench/special_edit.swift）で入れる．
set -euo pipefail

BENCH="$(cd "$(dirname "$0")" && pwd)"
DATA="${ML_BENCH_DATA:-${CLAUDE_JOB_DIR:?CLAUDE_JOB_DIR か ML_BENCH_DATA を指定してください}/bench}"
CLIPS="$DATA/clips"
OUT="${1:-$DATA/special}"
mkdir -p "$OUT"
MANIFEST="$OUT/manifest.txt"

FF=(ffmpeg -nostdin -hide_banner -v error -y)
COMMON=(-map_metadata -1 -map_chapters -1 -an -threads 1 -fflags +bitexact -flags:v +bitexact)
LIVE3=(-ss 1 -i "$CLIPS/live.mp4" -frames:v 90)      # live の 1 秒から 90 フレーム（1 人）
LISTEN3=(-ss 0 -i "$CLIPS/listen2.mp4" -frames:v 180)  # listen2 の先頭から 180 フレーム（3 秒，複数人）

# 名前|拡張子|説明|コマンド（$O が出力，$T が一時ファイル）
SPECS=(
  "rot90|mp4|回転のメタデータ 90°（画素は 1280x720，表示は縦）|${FF[*]} ${LIVE3[*]} -vf scale=1280:720 -c:v libx264 -preset medium -crf 18 -bf 0 -pix_fmt yuv420p ${COMMON[*]} \$T && ${FF[*]} -display_rotation 90 -i \$T -c copy ${COMMON[*]} \$O"
  "rot180|mp4|回転のメタデータ 180°|${FF[*]} ${LIVE3[*]} -vf scale=1280:720 -c:v libx264 -preset medium -crf 18 -bf 0 -pix_fmt yuv420p ${COMMON[*]} \$T && ${FF[*]} -display_rotation 180 -i \$T -c copy ${COMMON[*]} \$O"
  "rot270|mp4|回転のメタデータ 270°（-90°）|${FF[*]} ${LIVE3[*]} -vf scale=1280:720 -c:v libx264 -preset medium -crf 18 -bf 0 -pix_fmt yuv420p ${COMMON[*]} \$T && ${FF[*]} -display_rotation -90 -i \$T -c copy ${COMMON[*]} \$O"
  "odd_mjpeg_641x361|mov|奇数の大きさ 641x361 の MJPEG（4:2:0）|${FF[*]} ${LIVE3[*]} -vf scale=641:361 -c:v mjpeg -q:v 3 -pix_fmt yuvj420p ${COMMON[*]} \$O"
  "odd_h264_444_641x361|mp4|奇数の大きさ 641x361 の H.264 4:4:4|${FF[*]} ${LIVE3[*]} -vf scale=641:361 -c:v libx264 -preset medium -crf 18 -bf 0 -pix_fmt yuv444p ${COMMON[*]} \$O"
  "odd_prores_639x359|mov|奇数の大きさ 639x359 の ProRes 422 HQ|${FF[*]} ${LIVE3[*]} -vf scale=639:359 -c:v prores_ks -profile:v 3 -pix_fmt yuv422p10le ${COMMON[*]} \$O"
  "narrow_478x270|mp4|幅 640 未満（478x270）の H.264|${FF[*]} ${LIVE3[*]} -vf scale=478:270 -c:v libx264 -preset medium -crf 18 -bf 0 -pix_fmt yuv420p ${COMMON[*]} \$O"
  "bt709_tagged|mp4|色空間のタグ付き（BT.709，limited）の H.264|${FF[*]} ${LIVE3[*]} -vf scale=1280:720 -c:v libx264 -preset medium -crf 18 -bf 0 -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv ${COMMON[*]} \$O"
  "hevc|mp4|HEVC（hvc1）1280x720|${FF[*]} ${LIVE3[*]} -vf scale=1280:720 -c:v libx265 -preset medium -crf 20 -x265-params pools=none:frame-threads=1:log-level=error -tag:v hvc1 -pix_fmt yuv420p ${COMMON[*]} \$O"
  "empty_start|mov|先頭に 1.3 秒の空の編集（listen2，複数人）|${FF[*]} ${LISTEN3[*]} -c:v libx264 -preset medium -crf 18 -bf 0 -pix_fmt yuv420p ${COMMON[*]} \$T && swift $BENCH/special_edit.swift \$T \$O 0 1.3"
  "empty_mid|mov|途中（1.5 秒）に 0.5 秒の空の編集（listen2）|${FF[*]} ${LISTEN3[*]} -c:v libx264 -preset medium -crf 18 -bf 0 -pix_fmt yuv420p ${COMMON[*]} \$T && swift $BENCH/special_edit.swift \$T \$O 1.5 0.5"
)

if [ "${FORCE:-0}" != 1 ] && [ -f "$MANIFEST" ]; then
  status=0
  while IFS='|' read -r name sha; do
    actual=$(shasum -a 256 "$OUT/$name" | cut -d' ' -f1)
    if [ "$actual" = "$sha" ]; then echo "ok   $name"; else echo "DIFF $name ($actual != $sha)"; status=1; fi
  done < <(grep '^sha256|' "$MANIFEST" | cut -d'|' -f2-)
  exit $status
fi

{
  echo "# 生成：$(date '+%Y-%m-%d %H:%M:%S')"
  echo "# $(ffmpeg -version | head -1)"
  echo "# 元：${CLIPS}（make_clips.sh）"
} > "$MANIFEST.tmp"
TMPD=$(mktemp -d)
trap 'rm -rf "$TMPD"' EXIT
for spec in "${SPECS[@]}"; do
  IFS='|' read -r name ext note cmd <<< "$spec"
  O="$OUT/$name.$ext"
  T="$TMPD/$name.tmp.mp4"
  echo "== $name: $note"
  eval "${cmd//\$O/\"$O\"}" 2>&1 | grep -v "^$" || true
  [ -f "$O" ] || { echo "作れませんでした: $name"; exit 1; }
  n=$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$O")
  info=$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,pix_fmt,color_space -of csv=p=0 "$O")
  echo "   $n frames ($info)"
  {
    echo "clip|$name.$ext|frames=$n|$info|$note"
    echo "cmd|$name.$ext|${cmd//\$O/$O}"
  } >> "$MANIFEST.tmp"
done
for spec in "${SPECS[@]}"; do
  IFS='|' read -r name ext _ <<< "$spec"
  echo "sha256|$name.$ext|$(shasum -a 256 "$OUT/$name.$ext" | cut -d' ' -f1)" >> "$MANIFEST.tmp"
done
mv "$MANIFEST.tmp" "$MANIFEST"
grep -v '^cmd|' "$MANIFEST"
