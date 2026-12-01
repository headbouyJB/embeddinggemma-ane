"""Bench Core ML EmbeddingGemma packages with a length router (smallest bucket >= ntok, pad + mask).
usage: ane_bench.py CU OUTPREFIX SPEC [SPEC...] [--plan] [--sets fid,first64,all256,query] [--dyn]
  SPEC = PKG:BUCKET (one package per bucket) or PKG@FUNC:BUCKET (multifunction package function)
  --dyn: SPEC = PKG:MAXLEN, flexible-shape package; input padded to the next value in --dynpad (default: exact length)
CU = CPU_ONLY | CPU_AND_GPU | CPU_AND_NE | ALL
Outputs OUTPREFIX.json (+ .vec.npy for the fid set: 50 chunks + 10 queries, same order as results/ref-st-cpu-fp32,
written by bench/ref_st.py; REF_DIR overrides the directory)."""
import sys, os, json, time, statistics, resource, faulthandler, numpy as np
faulthandler.enable()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coremltools as ct  # no torch/transformers in this process; inputs are pre-tokenised by tokenize_sets.py

args = [x for x in sys.argv[1:] if not x.startswith("--")]
flags = {x.split("=")[0]: (x.split("=", 1)[1] if "=" in x else True) for x in sys.argv[1:] if x.startswith("--")}
cu, outp, specs = args[0], args[1], args[2:]
sets = (flags.get("--sets") or "fid,first64,all256,query").split(",")
dynpad = [int(x) for x in flags["--dynpad"].split(",")] if "--dynpad" in flags else None
TJ = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../results/tokens.json")))
TOK = TJ["tokens"]; TOK_MS_PER_TEXT = TJ["doc_tokenize_ms_mean"]
CU = getattr(ct.ComputeUnit, cu)
res = {"cu": cu, "specs": specs, "loads": []}
models = {}; PATHS = {}
t_all = time.perf_counter()
for sp in specs:
    p, b = sp.rsplit(":", 1); b = int(b)
    fn = None
    if "@" in p: p, fn = p.split("@")
    t0 = time.perf_counter()
    PATHS[b] = p
    if p.rstrip("/").endswith(".mlmodelc"):  # pre-compiled: the ANE compile cache applies (see docs/embeddinggemma-300m.md)
        models[b] = ct.models.CompiledMLModel(p, compute_units=CU, function_name=fn) if fn else ct.models.CompiledMLModel(p, compute_units=CU)
    else:
        models[b] = ct.models.MLModel(p, compute_units=CU, function_name=fn) if fn else ct.models.MLModel(p, compute_units=CU)
    dt = time.perf_counter() - t0
    res["loads"].append({"spec": sp, "load_s": dt}); print(f"load {sp} {dt:.1f} s", flush=True)
res["load_total_s"] = time.perf_counter() - t_all
res["rss_after_load_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
buckets = sorted(models)
pad_stats = {"real": 0, "padded": 0}
BUFS = {}

def enc(text):
    ids = TOK[text]
    n = len(ids)
    if "--dyn" in flags:
        b = buckets[-1]; ids = ids[:b]; n = len(ids)
        L = next((x for x in dynpad if x >= n), n) if dynpad else n
        m = models[b]
    else:
        b = next((x for x in buckets if x >= n), buckets[-1]); ids = ids[:b]; n = len(ids); L = b
        m = models[b]
    pad_stats["real"] += n; pad_stats["padded"] += L
    # Persistent per-shape input buffers, filled in place. Core ML's MLE5ExecutionStream resetAfterLingering
    # releases the previous input MLFeatureValue on a background dispatch queue; when that dropped the last
    # reference to a numpy array, coremltools freed it there without the GIL -> SIGSEGV in _PyObject_Free
    # (see docs/embeddinggemma-300m.md, "Known issues"). Keeping the arrays alive avoids the free.
    if L not in BUFS:
        BUFS[L] = (np.zeros((1, L), np.int32), np.zeros((1, L), np.int32))
        if "--ext" in flags: BUFS[L] += ext_static(L)
    x, am = BUFS[L][:2]; x[:] = 0; am[:] = 0; x[0, :n] = ids; am[0, :n] = 1
    d = {"input_ids": x, "attention_mask": am}
    if "--ext" in flags:  # flexible-shape package with rope/mask inputs (eg_ane.EGX); timed as part of embed()
        lc, ls, gc, gs, win, sm = BUFS[L][2:]
        np.copyto(sm[0, 0], win); sm[0, 0, :, n:] = -10000.0
        d.update({"lcos": lc, "lsin": ls, "gcos": gc, "gsin": gs, "smask": sm})
    return m, d, n

def _rope(theta, L):
    inv = 1.0 / (theta ** (np.arange(0, 256, 2, dtype=np.float32) / 256)); f = np.outer(np.arange(L, dtype=np.float32), inv)
    e = np.concatenate((f, f), -1); return np.cos(e).astype(np.float16), np.sin(e).astype(np.float16)

def ext_static(L):
    lc, ls = _rope(10_000.0, L); gc, gs = _rope(1_000_000.0, L); pos = np.arange(L)
    win = ((np.abs(pos[:, None] - pos[None, :]) >= 257) * -10000.0).astype(np.float16)
    return (lc, ls, gc, gs, win, np.zeros((1, 1, L, L), np.float16))

DEBUG = os.environ.get("DEBUG")
def embed(text):
    m, d, n = enc(text)
    if DEBUG: print("predict", d["input_ids"].shape, n, flush=True)
    return m.predict(d)["embedding"][0], n

res["tokenize_ms_per_text"] = TOK_MS_PER_TEXT
if "--plan" in flags:
    from coremltools.models.compute_plan import MLComputePlan
    from collections import Counter
    res["plan"] = {}
    for b, m in models.items():
        fn = None
        for sp in specs:
            if sp.endswith(f":{b}") and "@" in sp: fn = sp.split("@")[1].split(":")[0]
        plan = MLComputePlan.load_from_path(path=PATHS[b] if PATHS[b].endswith(".mlmodelc") else m.get_compiled_model_path(), compute_units=CU)
        cnt = Counter(); cost = Counter(); ops_cpu = Counter()
        for fname, f in plan.model_structure.program.functions.items():
            if fn and fname != fn: continue
            for op in f.block.operations:
                u = plan.get_compute_device_usage_for_mlprogram_operation(op)
                if u is None: continue
                dev = type(u.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "")
                cnt[dev] += 1
                c = plan.get_estimated_cost_for_mlprogram_operation(op)
                if c is not None: cost[dev] += c.weight
                if dev != "NeuralEngine": ops_cpu[op.operator_name] += 1
        res["plan"][b] = {"ops": dict(cnt), "est_cost_share": {k: round(v, 4) for k, v in cost.items()}, "non_ane_ops": dict(ops_cpu)}
        print(f"plan bucket {b}: {dict(cnt)} cost share {res['plan'][b]['est_cost_share']} non-ANE {dict(ops_cpu)}", flush=True)

if "fid" in sets:
    T = TJ["fid"]; V = []; trunc = 0
    for x in T:
        v, n = embed(x); V.append(v); trunc += len(TOK[x]) > n
    V = np.stack(V).astype(np.float32); np.save(outp + ".vec.npy", V)
    RD = os.environ.get("REF_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../results"))
    REF = np.load(os.path.join(RD, "ref-st-cpu-fp32.vec.npy"))
    nt = np.array(json.load(open(os.path.join(RD, "ref-st-cpu-fp32.ntok.json"))))
    nv = V / np.linalg.norm(V, axis=1, keepdims=True); c = (nv * REF).sum(1); d = c[:50]; lg = nt[:50] > 512
    res["fid"] = {"nonfinite": int((~np.isfinite(V)).sum()), "truncated": int(trunc), "docs_min": float(np.nanmin(d)), "docs_mean": float(np.nanmean(d)),
                  "gt512_min": float(np.nanmin(d[lg])), "q_min": float(np.nanmin(c[50:])), "q_mean": float(np.nanmean(c[50:]))}
    print("fid", json.dumps(res["fid"]), flush=True)

def tput(name, docs, reps=2):
    for x in docs[:4]: embed(x)  # warm every bucket path used early
    best = None
    for r in range(reps):
        pad_stats["real"] = pad_stats["padded"] = 0
        t0 = time.perf_counter(); toks = 0
        for x in docs: toks += embed(x)[1]
        dt = time.perf_counter() - t0
        rr = {"chunks": len(docs), "tokens": toks, "s": dt, "tok_per_s": toks / dt, "chunks_per_s": len(docs) / dt,
              "pad_overhead": pad_stats["padded"] / pad_stats["real"] - 1}
        if not best or rr["tok_per_s"] > best["tok_per_s"]: best = rr
    res[name] = best
    print(f"{name}: {best['tok_per_s']:.0f} tok/s {best['chunks_per_s']:.1f} chunks/s pad +{best['pad_overhead']*100:.0f}% ({best['tokens']} tok, {best['s']:.2f} s)", flush=True)

docs = TJ["docs"]
if "first64" in sets: tput("first64", docs[:64])
if "all256" in sets: tput("all256", docs, reps=1)
if "query" in sets:
    Q = TJ["queries"] * 2
    for q in Q[:3]: embed(q)
    lat = []
    for q in Q:
        t0 = time.perf_counter(); embed(q); lat.append((time.perf_counter() - t0) * 1000)
    lat.sort(); res["query_ms"] = {"median": statistics.median(lat), "p90": lat[int(len(lat) * .9) - 1], "min": lat[0]}
    print("query ms median %.2f p90 %.2f" % (res["query_ms"]["median"], res["query_ms"]["p90"]), flush=True)
res["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
json.dump(res, open(outp + ".json", "w"), indent=1)
print("peak rss GB %.2f" % res["peak_rss_gb"])
