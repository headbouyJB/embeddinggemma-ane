#!/bin/bash
# long-bucket fidelity (fid + long sets) and full-bucket latency for the given compiled buckets in pkg/c/. Run under lock.sh.
# usage (from eg2/): bench/longcheck.sh S [S ...]
cd "$(dirname "$0")/.."
SP=""; for S in "$@"; do SP="$SP pkg/c/eg2-$S.mlmodelc:$S"; done
bench/guard.sh diag-long-$1-$# bench/to.sh 1500 ../venv/bin/python bench/diag.py CPU_AND_NE $SP --sets=fid,long > /dev/null; grep -E "DIAG|Error" results/diag-long-$1-$#.log
bench/guard.sh blat-$1-$# bench/to.sh 900 ../venv/bin/python bench/bucket_lat.py CPU_AND_NE results/blat-$1-$#.json $SP > /dev/null; grep -E "S=|Error" results/blat-$1-$#.log; cat results/blat-$1-$#.rsspeak
