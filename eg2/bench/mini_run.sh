#!/bin/bash
# The checks run on the 16 GB M4 Mac mini, one step at a time: bash bench/mini_run.sh first|router|idle|lcpp
# Copy eg2/ with pkg/c/ (built on another Mac; the 2026-11-30 run used 12 buckets built before the MQA fold, without
# 2048; the current server needs buckets from the current bench/build.sh), weights/embed_f16.npy, weights/tokenizer.json and
# results/{tokens.json,ref-fid.vec.npy,ref-long.vec.npy} first. One process at a time under nice 10 (guard_mini.sh), a
# hard time limit on every load (to.sh). PY, GGUF and LLAMA_SERVER override the defaults below.
set -u; cd "$(dirname "$0")/.."; PY=${PY:-../venv/bin/python}; mkdir -p results
B="64 384 512 640 768 896 1024 1152 1280 1536 2304 4096"
SP=""; for S in $B; do SP="$SP pkg/c/eg2-$S.mlmodelc:$S"; done
case $1 in
first)  # per-bucket first load (ANE compile on this device), one fresh process per bucket, then cached reload
  for S in $B; do
    bench/guard_mini.sh first-$S bench/to.sh 300 $PY bench/bucket_lat.py CPU_AND_NE results/first-$S.json pkg/c/eg2-$S.mlmodelc:$S > /dev/null
    echo "first $S: $(grep -E 'S=|Alarm|KILL' results/first-$S.log | tr '\n' ' ')"
  done
  for S in $B; do
    bench/guard_mini.sh reload-$S bench/to.sh 120 $PY bench/bucket_lat.py CPU_AND_NE results/reload-$S.json pkg/c/eg2-$S.mlmodelc:$S > /dev/null
    echo "reload $S: $(grep -E 'S=|Alarm|KILL' results/reload-$S.log | tr '\n' ' ')"
  done ;;
router)
  bench/gpu_sample.sh results/mini-router.gpu bench/guard_mini.sh mini-router bench/to.sh 1500 $PY bench/ane_bench.py CPU_AND_NE results/mini-router $SP --plan --sets=fid,long,first64,all256,longtput,query
  grep -E "^load|^plan|^fid|^long|first64|all256|longtput|query ms|peak rss|Alarm|KILL|Error" results/mini-router.log | cut -c1-500; cat results/mini-router.rsspeak ;;
idle) bench/gpu_sample.sh results/mini-idle.gpu sleep 15 ;;
lcpp)
  PORT=18861; G=${GGUF:-../models/embeddinggemma-2-Q8_0.gguf}; LS=${LLAMA_SERVER:-../bin/llama-b12774/llama-server}
  lsof -nP -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1 && { echo "port busy"; exit 1; }
  nice -n 10 "$LS" -m "$G" --host 127.0.0.1 --port $PORT --embedding -c 8192 -b 8192 -ub 8192 -np 1 > results/mini-lcpp.server.log 2>&1 &
  SPID=$!; trap 'kill $SPID 2>/dev/null; wait $SPID 2>/dev/null' EXIT
  for i in $(seq 1 60); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; sleep 1; done
  ( peak=0; while kill -0 $SPID 2>/dev/null; do r=$(ps -o rss= -p $SPID | tr -d ' '); [ -n "$r" ] && [ "$r" -gt "$peak" ] && peak=$r && echo "$peak" > results/mini-lcpp.rsskb; sleep 0.5; done ) &
  bench/gpu_sample.sh results/mini-lcpp.gpu bench/to.sh 900 nice -n 10 $PY -I bench/lcpp_bench.py $PORT results/mini-lcpp
  echo "server peak RSS GB: $(awk '{printf "%.2f", $1*1024/1e9}' results/mini-lcpp.rsskb)" ;;   # ps rss is KiB; GB = 1e9 bytes, as ru_maxrss in ane_bench.py
*) echo "usage: bench/mini_run.sh first|router|idle|lcpp"; exit 2 ;;
esac
