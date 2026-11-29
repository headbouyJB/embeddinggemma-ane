"""fp32 exactness + activation ranges + fp16 simulation of the rewrite.
usage: probe.py N_DOCS ALPHA BETA [RC]  (BETA=auto env: calibrated) -> prints cos vs the ST fp32 reference
(results/ref-st-cpu-fp32.vec.npy from bench/ref_st.py),
the largest |x| per tensor kind, and fp16-sim cosine."""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eg_ane as E
torch.set_num_threads(8)
n, alpha, beta = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); E.RC = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0; E.NORM = os.environ.get("NORM", "plain")
REF = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../results/ref-st-cpu-fp32.vec.npy"))
st = E.load_st(); tk = st.tokenizer
T = E.fid_texts(); idx = list(range(min(n, 50))) + list(range(50, 60))
beta = E.calib_beta(st) if os.environ.get("BETA") == "auto" else beta
print("beta", beta)
m = E.EG(st).eval(); E.fold_scales(m, alpha, beta)
def run(i):
    e = tk(T[i], return_tensors="pt")
    with torch.no_grad(): return m(e["input_ids"], e["attention_mask"])[0].numpy()
def cos(a, b): return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
E.STATS = {}
c32 = [cos(run(i), REF[i]) for i in idx]
print(f"fp32 rewrite alpha={alpha} beta={beta} rc={E.RC}: min {min(c32):.6f} mean {np.mean(c32):.6f}")
agg = {}
for k, v in E.STATS.items():
    kind = k.split(".", 1)[1] if k.startswith("L") else k
    agg[kind] = max(agg.get(kind, 0), v)
print("max|x| by kind (fp16 max 65504):", json.dumps({k: float(f"{v:.4g}") for k, v in sorted(agg.items())}))
E.STATS = None; E.FP16SIM = True
c16 = [cos(run(i), REF[i]) for i in idx]
d = np.array(c16)
print(f"fp16-sim: docs min {np.nanmin(d[:-10]):.6f} mean {np.nanmean(d[:-10]):.6f} | queries min {np.nanmin(d[-10:]):.6f} | nan {int(np.isnan(d).sum())}")
