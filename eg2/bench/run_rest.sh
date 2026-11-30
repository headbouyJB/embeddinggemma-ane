#!/bin/bash
# After the short buckets exist: router bench (first loads = ANE compile on this device), cached reload, per-bucket
# latency, per-bucket ANE validation of the short buckets. Every Core ML step has a hard time limit. Run under lock.sh.
cd "$(dirname "$0")/.."
SP=""; for S in 64 384 512 640 768 896 1024 1152 1280 1536 1792 2304 3072 4096; do [ -d pkg/c/eg2-$S.mlmodelc ] && SP="$SP pkg/c/eg2-$S.mlmodelc:$S"; done
echo "buckets:$SP"
bench/gpu_sample.sh results/router-NE.gpu bench/guard.sh router-NE bench/to.sh 1800 ../venv/bin/python bench/ane_bench.py CPU_AND_NE results/router-NE $SP --plan --sets=fid,long,first64,all256,longtput,query
grep -E "^load|^plan|^fid|^long|first64|all256|longtput|query ms|peak rss|Alarm|Error" results/router-NE.log | cut -c1-400; cat results/router-NE.rsspeak
bench/guard.sh router-NE-reload bench/to.sh 600 ../venv/bin/python bench/ane_bench.py CPU_AND_NE results/router-NE-reload $SP --sets=query
grep -E "^load|query ms|Alarm|Error" results/router-NE-reload.log
LS=""; for S in 64 512 1024 1536 1792 2304 3072 4096; do LS="$LS pkg/c/eg2-$S.mlmodelc:$S"; done
# the faulty 2048 shape, timed only if built for the repro (ALLOW_2048=1 bench/build.sh 2048)
[ -d pkg/repro/eg2-2048.mlmodelc ] && LS="$LS pkg/repro/eg2-2048.mlmodelc:2048"
bench/guard.sh blat-post bench/to.sh 900 ../venv/bin/python bench/bucket_lat.py CPU_AND_NE results/blat-post.json $LS
grep -E "S=|Alarm|Error" results/blat-post.log
DS=""; for S in 64 384 512 640 768 896 1024 1152 1280; do DS="$DS pkg/c/eg2-$S.mlmodelc:$S"; done
bench/guard.sh diag-short bench/to.sh 1500 ../venv/bin/python bench/diag.py CPU_AND_NE $DS --sets=fid
grep -E "DIAG|Alarm|Error" results/diag-short.log | cut -c1-250
