#!/bin/bash
# usage: bench/lock.sh CMD...  takes a Neural Engine lock (mkdir; retry every 60 s), runs CMD, always releases.
# Use it so that two benchmark or build processes never share the ANE (their timings would mix). The lock directory is
# eg2/.ane-lock unless ANE_LOCK names another path (point several checkouts at one lock to serialise them).
L="${ANE_LOCK:-$(cd "$(dirname "$0")/.." && pwd)/.ane-lock}"
until mkdir "$L" 2>/dev/null; do echo "ane lock busy, waiting 60 s ($(date +%T))"; sleep 60; done
echo "pid $$ $(date -u +%FT%TZ)" > "$L/owner" 2>/dev/null
trap 'rm -f "$L/owner"; rmdir "$L" 2>/dev/null' EXIT INT TERM
"$@"
