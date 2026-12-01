#!/bin/bash
# usage: bench/lcpp_serve.sh LABEL   -> start llama-server b12774 with the Q8_0 GGUF, run lcpp_bench.py, stop
# expects bin/llama-b12774/llama-server and models/embeddinggemma-300M-Q8_0.gguf (see docs/embeddinggemma-300m.md)
set -u; LABEL=$1; cd "$(dirname "$0")/.."; mkdir -p results; PORT=${PORT:-18821}
nice -n 10 bin/llama-b12774/llama-server -m models/embeddinggemma-300M-Q8_0.gguf --host 127.0.0.1 --port $PORT --embedding -c 2048 -b 2048 -ub 2048 -np 1 > results/$LABEL.server.log 2>&1 &
SPID=$!; trap 'kill $SPID 2>/dev/null; wait $SPID 2>/dev/null' EXIT
for i in $(seq 1 60); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; sleep 1; done
( peak=0; while kill -0 $SPID 2>/dev/null; do r=$(ps -o rss= -p $SPID | tr -d ' '); [ -n "$r" ] && [ "$r" -gt "$peak" ] && peak=$r && echo "$peak" > results/$LABEL.rsskb; sleep 0.5; done ) &
nice -n 10 venv/bin/python -I bench/lcpp_bench.py $PORT results/$LABEL
echo "server peak RSS GB: $(echo "scale=2; $(cat results/$LABEL.rsskb)/1048576" | bc)"
