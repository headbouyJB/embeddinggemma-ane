#!/bin/bash
# Build the 10 fixed-length buckets: convert (fp16, default ANE-safe graph) to pkg/b/, then compile to pkg/c/.
# usage: bench/build.sh [S ...]   (default: 64 384 512 640 768 896 1024 1152 1280 1536). Peak RSS ~8 GB per conversion.
set -e; cd "$(dirname "$0")/.."; mkdir -p pkg/b pkg/c
BK=${*:-64 384 512 640 768 896 1024 1152 1280 1536}
for S in $BK; do
  [ -d pkg/b/eg-$S.mlpackage ] || bench/guard.sh conv-final-$S venv/bin/python bench/convert.py pkg/b/eg-$S.mlpackage $S
  grep -E "rewrite vs ST|saved" results/conv-final-$S.log || true
  [ -d pkg/c/eg-$S.mlmodelc ] || venv/bin/python bench/load_test.py compile pkg/b/eg-$S.mlpackage pkg/c/eg-$S.mlmodelc
done
du -sh pkg/b pkg/c
