#!/bin/bash
# usage: bench/gpu_sample.sh OUTFILE CMD...  samples IOAccelerator "Device Utilization %" every 0.25 s while CMD runs
# (no sudo); prints mean / max / share of samples > 10%.
OUT=$1; shift
"$@" & P=$!
: > "$OUT"
while kill -0 $P 2>/dev/null; do ioreg -r -d 1 -c IOAccelerator | grep -o '"Device Utilization %"=[0-9]*' | head -1 | cut -d= -f2 >> "$OUT"; sleep 0.25; done
wait $P
awk '{s+=$1; if($1>m)m=$1; if($1>10)h++; n++} END{printf "GPU util samples %d mean %.1f%% max %d%% >10%%: %.0f%%\n", n, s/n, m, 100*h/n}' "$OUT"
