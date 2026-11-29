#!/bin/bash
# Graph-variant sweep: convert each variant at S (default 128) and compare it on the device against the exact fp32
# graph (bench/diag.py). usage: bench/diag_sweep.sh [VARIANTS_FILE]   (default bench/diag_variants.txt)
# VARIANTS_FILE lines: NAME|convert.py flags|optional env (e.g. NLAYERS=6 or CU=CPU_AND_GPU)
cd "$(dirname "$0")/.."; mkdir -p pkg/diag results
S=${S:-128}; VF=${1:-bench/diag_variants.txt}
grep -v '^#' "$VF" | while IFS='|' read -r name flags envs; do
  [ -z "$name" ] && continue
  (
    [ -n "$envs" ] && export $envs
    [ -d pkg/diag/$name-$S.mlpackage ] || bench/guard.sh conv-diag-$name-$S venv/bin/python bench/convert.py pkg/diag/$name-$S.mlpackage $S $flags >/dev/null
    bench/guard.sh diag-$name-$S venv/bin/python bench/diag.py pkg/diag/$name-$S.mlpackage $S ${CU:-CPU_AND_NE} >/dev/null
    echo "$name [$flags${envs:+ $envs}] $(grep DIAG results/diag-$name-$S.log)"
  )
done
