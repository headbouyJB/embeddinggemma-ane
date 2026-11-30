#!/bin/bash
# 512-bucket ablation of the fp16 fixes: convert each variant, then ANE diag vs the exact fp32 rewrite.
cd "$(dirname "$0")/.."; mkdir -p pkg/abl
V=("a0:--ps none --gelu op" "a1:--ps none --gelu tanh" "a2:--ps auto:16 --gelu op" "a3:--ps auto:64 --gelu tanh" "a4:--ps auto:16 --gelu tanh --beta auto:32 --gamma auto:32" "ids:--emb ids")
for v in "${V[@]}"; do n=${v%%:*}; f=${v#*:}
  [ -d pkg/abl/$n.mlpackage ] || bench/guard.sh conv-abl-$n bench/to.sh 600 ../venv/bin/python bench/convert.py pkg/abl/$n.mlpackage 512 $f > /dev/null
  E=embeds; [ $n = ids ] && E=ids
  bench/guard.sh diag-abl-$n bench/to.sh 600 ../venv/bin/python bench/diag.py CPU_AND_NE pkg/abl/$n.mlpackage:512 --emb=$E > /dev/null
  echo "$n [$f] $(grep DIAG results/diag-abl-$n.log)"
done
