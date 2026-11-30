#!/bin/bash
# Build the vision packages: the 4 stage packages served on the ANE (layers 0-4, 4-8, 8-12, 12-16; the last one also
# pools and projects to soft tokens) and the single 16-layer package (for --vision-cu gpu, and the comparisons).
# Each step has a hard time limit (bench/to.sh, $TL s, default 600); a failed shape is recorded in
# results/build-failed.txt and skipped. Run from eg2/ under bench/lock.sh. Validate the result with
# vision/diag_vision.py and vision/e2e_ane.py (eg2/README.md) before serving it.
cd "$(dirname "$0")/.."; mkdir -p pkg/vb pkg/v results; TL=${TL:-600}
one() {  # NAME [convert_vision.py flags]
  local N=$1; shift
  [ -d pkg/v/$N.mlmodelc ] && return
  if ! bench/guard.sh vconv-$N bench/to.sh $TL ../venv/bin/python vision/convert_vision.py pkg/vb/$N.mlpackage "$@" > /dev/null || ! grep -q saved results/vconv-$N.log; then
    echo "$N convert failed/timeout $(date -u +%T)" | tee -a results/build-failed.txt; rm -rf pkg/vb/$N.mlpackage; return; fi
  if ! bench/to.sh $TL ../venv/bin/python bench/compile.py pkg/vb/$N.mlpackage pkg/v/$N.mlmodelc > results/vcompile-$N.log 2>&1; then
    echo "$N compile failed/timeout $(date -u +%T)" | tee -a results/build-failed.txt; rm -rf pkg/vb/$N.mlpackage pkg/v/$N.mlmodelc; return; fi
  mv pkg/vb/$N.mlpackage.args.json pkg/v/$N.args.json; rm -rf pkg/vb/$N.mlpackage
  echo "$N ok, $(head -1 results/vconv-$N.rsspeak)"
}
for st in 0:4 4:8 8:12 12:16; do one eg2-vision-2520-s${st%%:*}-${st##*:} --stage $st; done
one eg2-vision-2520
du -sh pkg/v
