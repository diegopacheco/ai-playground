#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
work=$(mktemp -d "$ROOT/.run/encode.XXXXXX")
trap 'rm -rf "$work"' EXIT
ffmpeg -hide_banner -loglevel error -loop 1 -framerate 24 -i artwork/guaiba.jpg -i artwork/track.png -i artwork/train.png \
  -f lavfi -i "anoisesrc=color=brown:amplitude=0.42:seed=37:sample_rate=48000" \
  -f lavfi -i "aevalsrc=0.055*sin(2*PI*(63*t+4*sin(t/3)))+0.045*sin(2*PI*111*t)*exp(-12*mod(t\,0.49))+0.04*sin(2*PI*139*t)*exp(-17*mod(t+0.12\,0.49)):s=48000" \
  -filter_complex "[0:v]scale=1280:720,setsar=1[city];[city][1:v]overlay=0:647[rail];[rail][2:v]overlay=x='-1194+156*t':y=382[v];[3:a]lowpass=f=1250[rumble];[rumble][4:a]amix=inputs=2:normalize=0,volume='0.04+0.83*pow(sin(PI*t/16),2)':eval=frame,afade=t=in:d=0.4,afade=t=out:st=15.5:d=0.5[a]" \
  -map '[v]' -map '[a]' -t 16 -pix_fmt yuv420p -c:v libvpx-vp9 -b:v 0 -crf 37 -deadline good -cpu-used 4 -row-mt 1 -threads 6 -g 144 \
  -c:a libopus -ac 1 -b:a 40k -cues_to_front 1 "$work/porto-alegre.webm"
ffmpeg -hide_banner -loglevel error -ss 8 -i "$work/porto-alegre.webm" -frames:v 1 -q:v 6 "$work/poster.jpg"
mv "$work/porto-alegre.webm" "$work/poster.jpg" site/media/
