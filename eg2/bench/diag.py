"""Device numerics of fixed-shape EG2 packages vs the exact fp32 torch rewrite on the SAME padded/truncated input,
and vs the ST fp32 reference. usage: diag.py CU PKG:S [PKG:S ...] [--sets fid,long] [--emb embeds|ids]
Loads one package at a time; texts longer than S are truncated to S for the rewrite comparison (vs-ref only
reported for texts that fit)."""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eg2_ane as E
import coremltools as ct
args = [x for x in sys.argv[1:] if not x.startswith("--")]
fl = dict(x.split("=", 1) for x in sys.argv[1:] if x.startswith("--") and "=" in x)
cu = getattr(ct.ComputeUnit, args[0]); emb = fl.get("--emb", "embeds"); sets = fl.get("--sets", "fid").split(",")
R = os.path.join(E.ROOT, "results"); TJ = json.load(open(os.path.join(R, "tokens.json")))
W = E.load_weights(); EMBT = W["embed_tokens.weight"].half()
for sp in args[1:]:
    p, S = sp.rsplit(":", 1); S = int(S)
    ref = E.EG2(W, S, "ids").eval()   # exact fp32, no folds (folds are exact)
    m = ct.models.MLModel(p, compute_units=cu) if p.endswith(".mlpackage") else ct.models.CompiledMLModel(p, compute_units=cu)
    for s in sets:
        REF = np.load(os.path.join(R, f"ref-{s}.vec.npy")); cr, cf, nt = [], [], []
        for x, rv in zip(TJ[s], REF):
            full = TJ["tokens"][x]; ids = full[:S]; n = len(ids)
            xi = np.zeros((1, S), np.int32); xi[0, :n] = ids; am = np.zeros((1, S), np.int32); am[0, :n] = 1
            d = {"embeds": EMBT[torch.tensor(xi).long()].numpy()} if emb == "embeds" else {"input_ids": xi}
            d["attention_mask"] = am
            v = m.predict(d)["embedding"][0].astype(np.float32); v /= np.linalg.norm(v)
            with torch.no_grad(): r = ref(torch.tensor(xi), torch.tensor(am))[0].numpy()
            cf.append(float(v @ r)); cr.append(float(v @ rv) if len(full) <= S else np.nan); nt.append(len(full))
        cf, cr, nt = np.array(cf), np.array(cr), np.array(nt)
        if s == "fid":
            lg = nt[:50] > 512
            print(f"DIAG {os.path.basename(p)} S={S} {args[0]} fid: vs-rewrite docs min {cf[:50].min():.6f} mean {cf[:50].mean():.6f} q min {cf[50:].min():.6f} | "
                  f"vs-ref docs min {np.nanmin(cr[:50]):.6f} >512 min {np.nanmin(cr[:50][lg]) if np.isfinite(cr[:50][lg]).any() else float('nan'):.6f} q min {np.nanmin(cr[50:]):.6f} "
                  f"(fit {int(np.isfinite(cr[:50]).sum())}/50) nonfinite {int((~np.isfinite(cf)).sum())}", flush=True)
        else:
            print(f"DIAG {os.path.basename(p)} S={S} {args[0]} {s}: " + " ".join(f"{n}:{a:.6f}/{b:.6f}" for n, a, b in zip(nt, cf, cr)) + "  (vs-rewrite/vs-ref)", flush=True)
    del m
