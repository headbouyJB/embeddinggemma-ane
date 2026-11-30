#!/bin/bash
# Tighter guard for a small machine that is also doing other work (used on the 16 GB M4 Mac mini).
# usage: bench/guard_mini.sh LABEL CMD...   (paths in CMD are relative to the repo root)
# nice -n 10; kills ONLY its own child tree (tracked from $!) if free+inactive < 3 GB or tree RSS > 3 GB.
set -u; LABEL=$1; shift; cd "$(dirname "$0")/.."; mkdir -p results
fi_gb() { vm_stat | awk '/page size of/{ps=$8} /Pages free/{f=$3} /Pages inactive/{i=$3} /Pages speculative/{s=$3} END{printf "%.2f", (f+i+s)*ps/1e9}'; }
F=$(fi_gb); echo "free+inactive GB before: $F"; awk -v f=$F 'BEGIN{exit !(f<4)}' && { echo "memory tight (<4 GB), abort"; exit 2; }
/usr/bin/time -l nice -n 10 "$@" > "results/$LABEL.log" 2>&1 &
TPID=$!
tree() { local p=$1; echo $p; for c in $(ps -axo pid=,ppid= | awk -v P=$p '$2==P{print $1}'); do tree $c; done; }
trap 'for p in $(tree $TPID); do kill $p 2>/dev/null; done' EXIT
KILLED=0; peak=0; minf=999
while kill -0 $TPID 2>/dev/null; do
  r=0; for p in $(tree $TPID); do x=$(ps -o rss= -p $p 2>/dev/null | tr -d ' '); r=$((r + ${x:-0})); done
  [ "$r" -gt "$peak" ] && peak=$r
  f=$(fi_gb); awk -v f=$f -v m=$minf 'BEGIN{exit !(f<m)}' && minf=$f
  if [ "$r" -gt 3000000 ] || awk -v f=$f 'BEGIN{exit !(f<3)}'; then echo "GUARD KILL free+inactive=$f GB rss_kb=$r" | tee -a "results/$LABEL.log"; for p in $(tree $TPID); do kill $p 2>/dev/null; done; KILLED=1; break; fi
  sleep 0.5
done
wait $TPID 2>/dev/null; RC=$?
printf "peak tree RSS GB: %.2f\nmin free+inactive GB: %s\n" $(echo "$peak/1048576" | bc -l) $minf | tee "results/$LABEL.rsspeak"
# exit with the command's status (non-zero if the guard killed it; 2 if it never started for lack of memory)
[ "$KILLED" = 1 ] && [ "$RC" = 0 ] && RC=137
exit $RC
