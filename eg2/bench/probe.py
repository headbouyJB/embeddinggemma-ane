"""fp32 exactness of the EG2 rewrite vs the sentence-transformers fp32 reference + activation ranges + fp16 sim.
usage: probe.py [--sets fid,long] [--alpha A] [--beta auto:T|F] [--gamma auto:T|F] [--rc C] [--outs O] [--pad S]
       [--fp16sim] [--stats] [--emb embeds|ids]
  --pad S: pad every input to S (>= its length) with the attention mask, as a bucket would (else exact length).
Prints min/mean cosine per set, max|x| by tensor kind (and smallest 0.1%-quantile magnitude), fp16-sim cosine."""
import sys, os, json, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eg2_ane as E
torch.set_num_threads(8)
ap = argparse.ArgumentParser()
ap.add_argument("--sets", default="fid,long"); ap.add_argument("--alpha", type=float, default=1.0)
ap.add_argument("--beta", default="1"); ap.add_argument("--gamma", default="1"); ap.add_argument("--rc", type=float, default=1.0)
ap.add_argument("--outs", type=float, default=1.0); ap.add_argument("--pad", type=int, default=0)
ap.add_argument("--fp16sim", action="store_true"); ap.add_argument("--stats", action="store_true"); ap.add_argument("--emb", default="ids")
ap.add_argument("--maxlong", type=int, default=8192); ap.add_argument("--ps", default="none"); ap.add_argument("--ftz", action="store_true")
a = ap.parse_args()
R = os.path.join(E.ROOT, "results"); TJ = json.load(open(os.path.join(R, "tokens.json")))
W = E.load_weights(); tk = E.tokenizer()
E.RC = a.rc; E.OUTS = a.outs


def scales():
    cal = E.calib_texts()
    b = E.calib(W, cal, tk, "gu", float(a.beta[5:])) if a.beta.startswith("auto:") else float(a.beta)
    g = E.calib(W, cal, tk, "pgu", float(a.gamma[5:])) if a.gamma.startswith("auto:") else float(a.gamma)
    return b, g


beta, gamma = scales(); print("beta", beta, "\ngamma", gamma, flush=True)
if a.ps.startswith("auto:"):
    E.PS.update(E.calib_ps(lambda S: E.fold_scales(E.EG2(W, S).eval(), a.alpha, beta, gamma), E.calib_texts(), tk, float(a.ps[5:])))
    print("PS", json.dumps(E.PS), flush=True)
cache = {}


def model(S):
    if S not in cache:
        cache.clear()
        cache[S] = E.fold_scales(E.EG2(W, S, a.emb).eval(), a.alpha, beta, gamma)
    return cache[S]


EMB = W["embed_tokens.weight"].half().float()  # the fp16 table a package / client holds


@torch.no_grad()
def run(x):
    ids = TJ["tokens"][x]; n = len(ids); S = max(a.pad, n) if a.pad else n
    xi = torch.zeros(1, S, dtype=torch.int32); xi[0, :n] = torch.tensor(ids)
    am = torch.zeros(1, S, dtype=torch.int32); am[0, :n] = 1
    m = model(S)
    inp = EMB[xi.long()] if a.emb == "embeds" else xi
    return m(inp, am)[0].numpy(), n


def evalset(name):
    T = TJ[name]; REF = np.load(os.path.join(R, f"ref-{name}.vec.npy"))
    c = []; nt = []
    for x, r in zip(T, REF):
        if len(TJ["tokens"][x]) > a.maxlong: c.append(np.nan); nt.append(len(TJ["tokens"][x])); continue
        v, n = run(x); c.append(float(v @ r / np.linalg.norm(v))); nt.append(n)
    return np.array(c), np.array(nt)


def report(tag):
    for s in a.sets.split(","):
        c, nt = evalset(s)
        if s == "fid":
            d, q = c[:50], c[50:]
            print(f"{tag} fid: docs min {np.nanmin(d):.7f} mean {np.nanmean(d):.7f} | >512 min {np.nanmin(d[nt[:50] > 512]):.7f} | queries min {np.nanmin(q):.7f} | nan {int(np.isnan(c).sum())}", flush=True)
        else:
            print(f"{tag} {s}: " + " ".join(f"{n}:{v:.6f}" for n, v in zip(nt, c)) + f" | min {np.nanmin(c):.7f}", flush=True)


if a.stats: E.STATS = {}
report(f"fp32 alpha={a.alpha} rc={a.rc} outs={a.outs} pad={a.pad} emb={a.emb}")
if a.stats:
    agg = {}; per = {}
    for k, v in E.STATS.items():
        kind = k.split(".", 1)[1] if k.startswith("L") else k
        if kind.endswith(".q001"): agg[kind] = min(agg.get(kind, 1e30), v)
        else: agg[kind] = max(agg.get(kind, 0), v)
    print("max|x| (and q001 = 0.1% quantile of nonzero |x|) by kind:", json.dumps({k: float(f"{v:.4g}") for k, v in sorted(agg.items())}))
    for key in ("res3", "gu", "pgu", "down", "pproj", "ln1.ms", "ln3.ms", "ln4.ms", "ln5.ms", "scores", "o"):
        print(key, " ".join(f"{E.STATS.get(f'L{i}.{key}', 0):.3g}" for i in range(24)))
    for key in ("gu.q001", "pgu.q001", "down.q001", "pproj.q001"):
        print(key, " ".join(f"{E.STATS.get(f'L{i}.{key}', 0):.2g}" for i in range(24)))
    json.dump(E.STATS, open(os.path.join(R, f"stats-a{a.alpha}-b{a.beta}-g{a.gamma}.json"), "w"))
    E.STATS = None
if a.fp16sim:
    E.FP16SIM = True
    report("fp16-sim")
    if a.ftz:
        E.FTZ = True; report("fp16-sim+FTZ")
