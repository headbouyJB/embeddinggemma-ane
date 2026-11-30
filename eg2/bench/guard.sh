#!/bin/bash
# usage: bench/guard.sh LABEL CMD...   (paths in CMD are relative to eg2/)
# Runs CMD under nice -n 10 and /usr/bin/time -l; samples the summed RSS of the whole process tree
# every 0.5 s; kills the tree if it exceeds 16 GB (MAXKB) or system free memory drops below 15%.
# Also samples ANECompilerService RSS (ANE compile runs out of process). Writes results/LABEL.{log,rsspeak}.
set -u; LABEL=$1; shift
A="$(cd "$(dirname "$0")/.." && pwd)"; cd "$A"
mkdir -p results
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
MAXKB=${MAXKB:-16000000}
FREE=$(memory_pressure | awk -F': ' '/free percentage/{print $2}' | tr -d '%'); echo "free% before: $FREE"
[ "$FREE" -lt 30 ] && { echo "memory tight, abort"; exit 2; }
/usr/bin/time -l nice -n 10 "$@" > "results/$LABEL.log" 2>&1 &
TPID=$!
tree() { local p=$1; echo $p; for c in $(pgrep -P $p); do tree $c; done; }
trap 'for p in $(tree $TPID); do kill $p 2>/dev/null; done' EXIT
KILLED=0; peak=0; apeak=0
while kill -0 $TPID 2>/dev/null; do
  r=0; for p in $(tree $TPID); do x=$(ps -o rss= -p $p 2>/dev/null | tr -d ' '); r=$((r + ${x:-0})); done
  [ "$r" -gt "$peak" ] && peak=$r
  a=$(ps -axo rss=,comm= | awk '/ANECompilerService/{s+=$1} END{print s+0}'); [ "$a" -gt "$apeak" ] && apeak=$a
  f=$(memory_pressure | awk -F': ' '/free percentage/{print $2}' | tr -d '%')
  if [ "$r" -gt "$MAXKB" ] || [ "$f" -lt 15 ]; then echo "GUARD KILL free=$f rss_kb=$r" | tee -a "results/$LABEL.log"; for p in $(tree $TPID); do kill $p; done; KILLED=1; break; fi
  sleep 0.5
done
wait $TPID 2>/dev/null; RC=$?
printf "peak tree RSS GB: %.2f\npeak ANECompilerService RSS GB: %.2f\n" $(echo "$peak/1048576" | bc -l) $(echo "$apeak/1048576" | bc -l) | tee "results/$LABEL.rsspeak"
echo "free% after: $(memory_pressure | awk -F': ' '/free percentage/{print $2}')"
# exit with the command's status (non-zero if the guard killed it; 2 if it never started for lack of memory)
[ "$KILLED" = 1 ] && [ "$RC" = 0 ] && RC=137
exit $RC
