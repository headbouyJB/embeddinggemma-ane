#!/bin/bash
# Build fixed-length EG2 text buckets and validate each one on the ANE.
# usage (from eg2/, under bench/lock.sh): [FLAGS="..."] [TL=600] [VALIDATE=1] bench/build.sh S [S ...]
#   convert (fp16; the chosen graph = convert.py defaults + $FLAGS) to pkg/b/, compile to pkg/c/, drop the .mlpackage,
#   then run bench/diag.py on CPU_AND_NE: the bucket's output vs the exact fp32 rewrite on the same padded input, for the
#   60 fidelity texts. A bucket whose docs min or queries min is below $MINCOS (default 0.9999) is moved to pkg/bad/ and
#   never reaches pkg/c/, which is what the server loads. Needs results/tokens.json and results/ref-fid.vec.npy
#   (bench/ref_st.py) unless VALIDATE=0.
# Every step has a hard time limit (bench/to.sh, $TL s); a failed or hung shape is recorded in results/build-failed.txt
# and skipped.
# S=2048 is refused: that shape is numerically wrong on the ANE (eg2/README.md, Known issues). ALLOW_2048=1 builds it
# into pkg/repro/ only, for reproducing the fault; it is never placed in pkg/c/.
cd "$(dirname "$0")/.."; mkdir -p pkg/b pkg/c results; TL=${TL:-600}; MINCOS=${MINCOS:-0.9999}; VALIDATE=${VALIDATE:-1}
for S in "$@"; do
  OUT=pkg/c
  if [ "$S" = 2048 ]; then
    if [ "${ALLOW_2048:-0}" != 1 ]; then echo "2048: refused (wrong on the ANE; ALLOW_2048=1 builds it into pkg/repro/ for the repro)"; continue; fi
    OUT=pkg/repro; mkdir -p $OUT
  fi
  [ -d $OUT/eg2-$S.mlmodelc ] && { echo "$S: $OUT/eg2-$S.mlmodelc exists, skipped"; continue; }
  t0=$(date +%s)
  rm -f results/conv-$S.log results/conv-$S.rsspeak results/valid-$S.log results/compile-$S.log   # a stale log can never pass a new bucket
  if ! bench/guard.sh conv-$S bench/to.sh $TL ../venv/bin/python bench/convert.py pkg/b/eg2-$S.mlpackage $S $FLAGS > /dev/null || ! grep -q saved results/conv-$S.log; then
    echo "$S convert failed/timeout $(date -u +%T)" | tee -a results/build-failed.txt; rm -rf pkg/b/eg2-$S.mlpackage; continue; fi
  if ! bench/to.sh $TL ../venv/bin/python bench/compile.py pkg/b/eg2-$S.mlpackage pkg/b/eg2-$S.mlmodelc > results/compile-$S.log 2>&1; then
    echo "$S compile failed/timeout $(date -u +%T)" | tee -a results/build-failed.txt; rm -rf pkg/b/eg2-$S.mlpackage pkg/b/eg2-$S.mlmodelc; continue; fi
  cp pkg/b/eg2-$S.mlpackage.scales.json pkg/b/eg2-$S.scales.json; rm -rf pkg/b/eg2-$S.mlpackage pkg/b/eg2-$S.mlpackage.scales.json
  V="not validated"
  if [ "$VALIDATE" = 1 ] && [ "$OUT" = pkg/c ]; then
    # the first load here is also the on-device ANE compile, hence the same time limit
    bench/guard.sh valid-$S bench/to.sh $TL ../venv/bin/python bench/diag.py CPU_AND_NE pkg/b/eg2-$S.mlmodelc:$S --sets=fid > /dev/null
    L=$(grep -h "^DIAG" results/valid-$S.log | head -1)
    D=$(echo "$L" | sed -n 's/.*vs-rewrite docs min \([0-9.]*\).*/\1/p'); Q=$(echo "$L" | sed -n 's/.*vs-rewrite docs min [0-9.]* mean [0-9.]* q min \([0-9.]*\).*/\1/p')
    if [ -z "$D" ] || [ -z "$Q" ] || awk -v d="$D" -v q="$Q" -v m="$MINCOS" 'BEGIN{exit !(d < m || q < m)}'; then
      mkdir -p pkg/bad; rm -rf pkg/bad/eg2-$S.mlmodelc; mv pkg/b/eg2-$S.mlmodelc pkg/bad/
      echo "$S FAILED ANE validation (docs min ${D:-?}, queries min ${Q:-?} < $MINCOS): moved to pkg/bad/" | tee -a results/build-failed.txt; continue
    fi
    V="ANE vs fp32 rewrite: docs min $D, queries min $Q"
  fi
  mv pkg/b/eg2-$S.mlmodelc $OUT/; mv pkg/b/eg2-$S.scales.json $OUT/
  echo "$S ok $(( $(date +%s) - t0 )) s, $(head -1 results/conv-$S.rsspeak), $(grep -h 'rewrite vs ST' results/conv-$S.log | head -1); $V"
done
du -sh pkg/c
