#!/bin/sh
# video/demo.webm -> docs/img/demo.gif: 12 fps, 960 px wide, one palette for the whole clip
# (palettegen/paletteuse keeps text sharp at 256 colours). FFMPEG overrides the binary.
set -eu
cd "$(dirname "$0")"
FFMPEG="${FFMPEG:-ffmpeg}"
OUT=../../docs/img/demo.gif
FILTERS="fps=12,scale=960:-1:flags=lanczos"
"$FFMPEG" -v error -y -i video/demo.webm \
  -vf "$FILTERS,split[a][b];[a]palettegen=max_colors=192:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" \
  -loop 0 "$OUT"
ls -lh "$OUT"
