"""Numeric error of a fixed-shape package vs the exact fp32 torch rewrite on the SAME padded/truncated input.
usage: diag.py PKG S CU [N_DOCS]   (isolates device numerics from truncation)"""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eg_ane as E
E.NLAYERS = int(os.environ.get("NLAYERS", 24))
import coremltools as ct
pkg, S, cu = sys.argv[1], int(sys.argv[2]), sys.argv[3]; nd = int(sys.argv[4]) if len(sys.argv) > 4 else 20
st = E.load_st(); tk = st.tokenizer; ref = E.EG(st, seq=S).eval()
m = ct.models.MLModel(pkg, compute_units=getattr(ct.ComputeUnit, cu))
T = E.fid_texts()[:nd] + E.fid_texts()[50:]
c = []
for x in T:
    e = tk(x, padding="max_length", truncation=True, max_length=S, return_tensors="np")
    d = {"input_ids": e["input_ids"].astype(np.int32), "attention_mask": e["attention_mask"].astype(np.int32)}
    v = m.predict(d)["embedding"][0]
    with torch.no_grad(): r = ref(torch.tensor(d["input_ids"]), torch.tensor(d["attention_mask"]))[0].numpy()
    c.append(float(v @ r / np.linalg.norm(v) / np.linalg.norm(r)))
c = np.array(c)
print(f"DIAG {os.path.basename(pkg)} S={S} {cu}: docs(trunc) min {c[:nd].min():.6f} mean {c[:nd].mean():.6f} | queries min {c[nd:].min():.6f} mean {c[nd:].mean():.6f}")
