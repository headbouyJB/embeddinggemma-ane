"""per-layer max|x| of key tensors (fp32 torch, alpha 1/16, rc 1/128) over 10 docs + 10 queries"""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eg_ane as E
st = E.load_st(); tk = st.tokenizer; E.RC = 1/128
m = E.EG(st).eval(); E.fold_scales(m, 1/16, 1)
E.STATS = {}
T = E.fid_texts(); T = T[:10] + T[50:]
for x in T:
    e = tk(x, return_tensors="pt")
    with torch.no_grad(): m(e["input_ids"], e["attention_mask"])
keys = ["q", "k", "v", "qn.out", "kn.out", "scores", "o", "ln2.out", "res1", "gate", "up", "gu", "down", "ln4.ms", "ln4.out", "res2", "ln1.out", "ln3.out"]
print("L  " + " ".join(f"{k:>8}" for k in keys))
for i in range(24):
    print(f"{i:2d} " + " ".join(f"{E.STATS.get(f'L{i}.'+k, 0):8.4g}" for k in keys))
print({k: E.STATS[k] for k in ("final.out", "pooled", "embed")})
