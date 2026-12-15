#!/usr/bin/env bash
# Build the Part 5 test video (59 s) from three clips of Intel's "sample-videos"
# collection (https://github.com/intel-iot-devkit/sample-videos, CC BY 4.0):
#   1. worker-zone-detection.mp4      33-46 s  two workers WITH hard hats, high camera
#   2. people-detection.mp4           27-47 s  four people WITHOUT, two of them in ordinary hats, high camera
#   3. face-demographics-walking.mp4  17-43 s  five people WITHOUT, walking up a corridor
# No single open clip shows all of this, so the three are joined with hard cuts.
# All are resized to 1280x720 at 12 fps, a realistic rate for an edge box.
# Usage: bash scripts/part5/make_demo_video.sh [folder for the downloads]
set -euo pipefail
SRC=${1:-part5/source_clips}; OUT=part5/gate_demo.mp4
URL=https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master
mkdir -p "$SRC" part5
for v in worker-zone-detection.mp4 people-detection.mp4 face-demographics-walking.mp4; do
  [ -s "$SRC/$v" ] || curl -fL --retry 5 -o "$SRC/$v" "$URL/$v"
done
F="fps=12,scale=1280:720,setsar=1,setpts=PTS-STARTPTS"
ffmpeg -v error -y -ss 33 -t 13 -i "$SRC/worker-zone-detection.mp4" -ss 27 -t 20 -i "$SRC/people-detection.mp4" \
  -ss 17 -t 26 -i "$SRC/face-demographics-walking.mp4" \
  -filter_complex "[0:v]$F[a];[1:v]$F[b];[2:v]$F[c];[a][b][c]concat=n=3:v=1[v]" -map "[v]" -an -c:v libx264 -crf 20 -pix_fmt yuv420p "$OUT"
ffprobe -v error -show_entries format=duration -of csv=p=0 "$OUT"
