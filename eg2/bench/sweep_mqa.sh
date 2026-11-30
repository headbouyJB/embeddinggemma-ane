#!/bin/bash
# fault-window sweep for the MQA-fold build: shapes around the old S = 2048 fault, converted with the default (mqa-fold)
# graph into pkg/sw2/ (never pkg/c/), then ANE diag on the fid and long sets. Run under bench/lock.sh. Every step has a
# hard time limit ($TL s, default 600); a failed shape is recorded and skipped, never retried.
cd "$(dirname "$0")/.."; mkdir -p pkg/sw2; TL=${TL:-600}
for S in "$@"; do
  P=pkg/sw2/eg2-$S
  if [ "$S" = 2048 ] && [ -d pkg/c/eg2-2048.mlmodelc ]; then P=pkg/c/eg2-2048
  elif [ ! -d $P.mlmodelc ]; then
    bench/guard.sh conv-sw2-$S bench/to.sh $TL ../venv/bin/python bench/convert.py $P.mlpackage $S > /dev/null || { echo "$S convert failed" | tee -a results/sweep-mqa-failed.txt; rm -rf $P.mlpackage; continue; }
    bench/to.sh $TL ../venv/bin/python bench/compile.py $P.mlpackage $P.mlmodelc > results/compile-sw2-$S.log 2>&1 || { echo "$S compile failed" | tee -a results/sweep-mqa-failed.txt; rm -rf $P.mlpackage $P.mlmodelc; continue; }
    rm -rf $P.mlpackage
  fi
  bench/guard.sh diag-sw2-$S bench/to.sh $TL ../venv/bin/python bench/diag.py CPU_AND_NE $P.mlmodelc:$S --sets=fid,long > /dev/null || echo "$S diag failed/timeout" | tee -a results/sweep-mqa-failed.txt
  echo "$S $(grep -h DIAG results/diag-sw2-$S.log | sed 's/^DIAG //' | tr '\n' ' ')"
done
