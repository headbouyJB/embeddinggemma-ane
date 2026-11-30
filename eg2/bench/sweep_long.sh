#!/bin/bash
# shape sweep around the 2048 bucket (faulty in the old repeat form; convert.py's default is now the MQA fold, see
# sweep_mqa.sh): convert+compile into pkg/sw/ (never pkg/c/), ANE diag (fid, long).
# Run under lock.sh. The 2048b compile is the one that hung once (eg2/README.md, Known issues); every step here has a
# hard time limit (bench/to.sh, $TL s, default 600), which the original sweep did not have.
cd "$(dirname "$0")/.."; mkdir -p pkg/sw; TL=${TL:-600}
for v in "1792:" "2304:" "2560:" "3072:" "2048p:--ps auto:16" "2048b:--beta auto:32 --gamma auto:32"; do
  n=${v%%:*}; f=${v#*:}; S=${n%%[a-z]*}
  if [ ! -d pkg/sw/$n.mlmodelc ]; then
    bench/guard.sh conv-sw-$n bench/to.sh $TL ../venv/bin/python bench/convert.py pkg/sw/$n.mlpackage $S $f > /dev/null
    bench/to.sh $TL ../venv/bin/python bench/compile.py pkg/sw/$n.mlpackage pkg/sw/$n.mlmodelc > /dev/null 2>&1; rm -rf pkg/sw/$n.mlpackage
  fi
  bench/guard.sh diag-sw-$n bench/to.sh $TL ../venv/bin/python bench/diag.py CPU_AND_NE pkg/sw/$n.mlmodelc:$S --sets=fid,long > /dev/null
  echo "$n [$f] $(grep DIAG results/diag-sw-$n.log | tr '\n' ' ')"
done
