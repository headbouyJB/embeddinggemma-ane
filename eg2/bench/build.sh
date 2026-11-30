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
# Every bucket uses the exact MQA fold for attention (convert.py --attn mqa-fold, the default), which fixes the S = 2048
# fault of the older repeat_interleave form (eg2/README.md, Known issues) and carries the build marker the server checks.
# FLAGS with any other --attn form (e.g. FLAGS="--attn repeat", for the repro) builds into pkg/repro/ only, unvalidated;
# such a package is never placed in pkg/c/, and the server would refuse it anyway (no mqa-fold marker).
# An existing pkg/c/ bucket without the marker (built before the fold) is moved to pkg/old/ and rebuilt, not skipped.
cd "$(dirname "$0")/.."; mkdir -p pkg/b pkg/c results; TL=${TL:-600}; MINCOS=${MINCOS:-0.9999}; VALIDATE=${VALIDATE:-1}
case " $FLAGS " in *" --attn mqa-fold "*|*" --attn=mqa-fold "*) OUT0=pkg/c ;; *" --attn"*) OUT0=pkg/repro ;; *) OUT0=pkg/c ;; esac
for S in "$@"; do
  OUT=$OUT0; mkdir -p $OUT
  if [ "$OUT" = pkg/c ] && [ -d "pkg/c/eg2-$S.mlmodelc" ] && ! grep -aqs "mqa-fold" "pkg/c/eg2-$S.mlmodelc/coremldata.bin"; then
    # a bucket from before the MQA fold (no build marker; the server would skip it): move it aside and rebuild
    mkdir -p pkg/old; D="pkg/old/eg2-$S.mlmodelc"; [ -e "$D" ] && D="pkg/old/eg2-$S.$(date +%Y%m%d%H%M%S).mlmodelc"
    mv "pkg/c/eg2-$S.mlmodelc" "$D"; [ -f "pkg/c/eg2-$S.scales.json" ] && mv "pkg/c/eg2-$S.scales.json" "${D%.mlmodelc}.scales.json"
    echo "$S: pkg/c/eg2-$S.mlmodelc had no mqa-fold marker: moved to $D, rebuilding"
  fi
  [ -d $OUT/eg2-$S.mlmodelc ] && { echo "$S: $OUT/eg2-$S.mlmodelc exists, skipped"; continue; }
  t0=$(date +%s)
  rm -f results/conv-$S.log results/conv-$S.rsspeak results/valid-$S.log results/compile-$S.log   # a stale log can never pass a new bucket
  if ! bench/guard.sh conv-$S bench/to.sh $TL ../venv/bin/python bench/convert.py pkg/b/eg2-$S.mlpackage $S $FLAGS > /dev/null || ! grep -q saved results/conv-$S.log; then
    echo "$S convert failed/timeout $(date -u +%T)" | tee -a results/build-failed.txt; rm -rf pkg/b/eg2-$S.mlpackage; continue; fi
  if ! bench/to.sh $TL ../venv/bin/python bench/compile.py pkg/b/eg2-$S.mlpackage pkg/b/eg2-$S.mlmodelc > results/compile-$S.log 2>&1; then
    echo "$S compile failed/timeout $(date -u +%T)" | tee -a results/build-failed.txt; rm -rf pkg/b/eg2-$S.mlpackage pkg/b/eg2-$S.mlmodelc; continue; fi
  cp pkg/b/eg2-$S.mlpackage.scales.json pkg/b/eg2-$S.scales.json; rm -rf pkg/b/eg2-$S.mlpackage pkg/b/eg2-$S.mlpackage.scales.json
  if [ "$OUT" = pkg/c ] && ! grep -aq "mqa-fold" pkg/b/eg2-$S.mlmodelc/coremldata.bin; then   # the server's build marker
    echo "$S has no eg2.attn=mqa-fold marker: not placed in pkg/c/" | tee -a results/build-failed.txt; rm -rf pkg/b/eg2-$S.mlmodelc; continue; fi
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
  echo "$S ok -> $OUT $(( $(date +%s) - t0 )) s, $(head -1 results/conv-$S.rsspeak), $(grep -h 'rewrite vs ST' results/conv-$S.log | head -1); $V"
done
du -sh pkg/c
