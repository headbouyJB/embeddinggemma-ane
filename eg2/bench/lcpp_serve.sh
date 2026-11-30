#!/bin/bash
# usage (from eg2/): bench/lcpp_serve.sh LABEL [GGUF]  -> llama-server b12774 with the EG2 GGUF (default Q8_0), run lcpp_bench.py, stop (own PID only)
set -u; LABEL=$1; cd "$(dirname "$0")/.."; mkdir -p results; PORT=${PORT:-18831}
G=${2:-../models/embeddinggemma-2-Q8_0.gguf}   # ggml-org/embeddinggemma-2-GGUF (eg2/README.md, Reproduce)
nice -n 10 ../bin/llama-b12774/llama-server -m "$G" --host 127.0.0.1 --port $PORT --embedding -c 8192 -b 8192 -ub 8192 -np 1 > results/$LABEL.server.log 2>&1 &
SPID=$!; trap 'kill $SPID 2>/dev/null; wait $SPID 2>/dev/null' EXIT
for i in $(seq 1 60); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; sleep 1; done
( peak=0; while kill -0 $SPID 2>/dev/null; do r=$(ps -o rss= -p $SPID | tr -d ' '); [ -n "$r" ] && [ "$r" -gt "$peak" ] && peak=$r && echo "$peak" > results/$LABEL.rsskb; sleep 0.5; done ) &
nice -n 10 ../venv/bin/python -I bench/lcpp_bench.py $PORT results/$LABEL
echo "server peak RSS GB: $(awk '{printf "%.2f", $1*1024/1e9}' results/$LABEL.rsskb)"   # ps rss is KiB; GB = 1e9 bytes, as ru_maxrss in ane_bench.py
