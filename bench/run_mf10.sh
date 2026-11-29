#!/bin/bash
# build the 10-bucket multifunction package and bench it. usage: bench/run_mf10.sh CU [LABEL] [ane_bench flags]
cd "$(dirname "$0")/.."; CU=${1:-CPU_AND_NE}; LABEL=${2:-mf10-$CU}; shift 2 2>/dev/null
MARK=$(mktemp); trap 'rm -f "$MARK"' EXIT  # .mlmodelc copies newer than this are ours
BK="64 384 512 640 768 896 1024 1152 1280 1536"; M=pkg/eg-mf10.mlpackage
if [ ! -d $M ]; then SP=""; for S in $BK; do SP="$SP pkg/b/eg-$S.mlpackage:$S"; done
  bench/guard.sh mkmf10 venv/bin/python bench/make_multifn.py $M $SP >/dev/null; grep saved results/mkmf10.log; cat results/mkmf10.rsspeak; du -sh $M; fi
L=""; for S in $BK; do L="$L $M@s$S:$S"; done
bench/gpu_sample.sh results/$LABEL.gpu bench/guard.sh $LABEL venv/bin/python bench/ane_bench.py $CU results/$LABEL $L "$@" | grep -E "GPU|segm|GUARD"
grep -E "^fid|^first|^all|^query|^peak" results/$LABEL.log; cat results/$LABEL.rsspeak
python3 -c "import json;d=json.load(open('results/$LABEL.json'));print('load_total_s',round(d['load_total_s'],1))"
find "${TMPDIR:-/tmp}" -maxdepth 1 -name "*.mlmodelc" -newer "$MARK" -print0 | xargs -0 -n1 rm -rf
