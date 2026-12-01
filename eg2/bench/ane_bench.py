"""Bench EG2 Core ML buckets with a length router (smallest bucket >= ntok, pad + mask), embeds-input packages.
usage: ane_bench.py CU OUTPREFIX PKG:S [PKG:S ...] [--plan] [--sets=fid,long,first64,all256,query] [--emb=embeds|ids]
  PKG = .mlpackage or compiled .mlmodelc. Inputs are pre-tokenised (results/tokens.json, bench/ref_st.py); the client
  gathers fp16 embedding rows from weights/embed_f16.npy (mmap) - that gather IS timed (it is part of embed()).
  Texts longer than the largest bucket are truncated to it (counted in "truncated").
Writes OUTPREFIX.json and OUTPREFIX.<set>.vec.npy (fid / long)."""
import sys, os, json, time, statistics, resource, faulthandler, numpy as np
faulthandler.enable()
import coremltools as ct
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
args = [x for x in sys.argv[1:] if not x.startswith("--")]
flags = {x.split("=")[0]: (x.split("=", 1)[1] if "=" in x else True) for x in sys.argv[1:] if x.startswith("--")}
cu, outp, specs = args[0], args[1], args[2:]
sets = (flags.get("--sets") or "fid,long,first64,all256,query").split(",")
EMBIN = flags.get("--emb", "embeds")
TJ = json.load(open(os.path.join(ROOT, "results", "tokens.json"))); TOK = TJ["tokens"]
ET = np.load(os.path.join(ROOT, "weights", "embed_f16.npy"), mmap_mode="r") if EMBIN == "embeds" else None
CU = getattr(ct.ComputeUnit, cu)
res = {"cu": cu, "specs": specs, "loads": []}
models = {}; PATHS = {}
t_all = time.perf_counter()
for sp in specs:
    p, b = sp.rsplit(":", 1); b = int(b); PATHS[b] = p
    t0 = time.perf_counter()
    models[b] = ct.models.CompiledMLModel(p, compute_units=CU) if p.rstrip("/").endswith(".mlmodelc") else ct.models.MLModel(p, compute_units=CU)
    dt = time.perf_counter() - t0; res["loads"].append({"spec": sp, "load_s": dt}); print(f"load {sp} {dt:.1f} s", flush=True)
res["load_total_s"] = time.perf_counter() - t_all
res["rss_after_load_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
buckets = sorted(models); pad_stats = {"real": 0, "padded": 0}; BUFS = {}


def enc(text):
    ids = TOK[text]
    b = next((x for x in buckets if x >= len(ids)), buckets[-1]); ids = ids[:b]; n = len(ids)
    pad_stats["real"] += n; pad_stats["padded"] += b
    # persistent per-shape input buffers, filled in place (Core ML resetAfterLingering / _PyObject_Free crash
    # workaround, see Known issues in docs/embeddinggemma-300m.md)
    if b not in BUFS:
        BUFS[b] = (np.zeros((1, b, 512), np.float16) if EMBIN == "embeds" else np.zeros((1, b), np.int32), np.zeros((1, b), np.int32))
    x, am = BUFS[b]; am[:] = 0; am[0, :n] = 1
    if EMBIN == "embeds":
        x[0, n:] = 0; np.take(ET, ids, axis=0, out=x[0, :n])
        d = {"embeds": x, "attention_mask": am}
    else:
        x[:] = 0; x[0, :n] = ids; d = {"input_ids": x, "attention_mask": am}
    return models[b], d, n


def embed(text):
    m, d, n = enc(text)
    return m.predict(d)["embedding"][0], n


if "--plan" in flags:
    from coremltools.models.compute_plan import MLComputePlan
    from collections import Counter
    res["plan"] = {}
    for b, m in models.items():
        path = PATHS[b] if PATHS[b].endswith(".mlmodelc") else m.get_compiled_model_path()
        plan = MLComputePlan.load_from_path(path=path, compute_units=CU)
        cnt = Counter(); cost = Counter(); other = Counter()
        for fname, f in plan.model_structure.program.functions.items():
            for op in f.block.operations:
                u = plan.get_compute_device_usage_for_mlprogram_operation(op)
                if u is None: continue
                dev = type(u.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "")
                cnt[dev] += 1
                c = plan.get_estimated_cost_for_mlprogram_operation(op)
                if c is not None: cost[dev] += c.weight
                if dev != "NeuralEngine": other[op.operator_name] += 1
        res["plan"][b] = {"ops": dict(cnt), "est_cost_share": {k: round(v, 4) for k, v in cost.items()}, "non_ane_ops": dict(other)}
        print(f"plan bucket {b}: {dict(cnt)} cost share {res['plan'][b]['est_cost_share']} non-ANE {dict(other)}", flush=True)

for s in ("fid", "long"):
    if s not in sets: continue
    T = TJ[s]; V = []; trunc = 0
    for x in T:
        v, n = embed(x); V.append(v); trunc += len(TOK[x]) > n
    V = np.stack(V).astype(np.float32); np.save(f"{outp}.{s}.vec.npy", V)
    REF = np.load(os.path.join(ROOT, "results", f"ref-{s}.vec.npy"))
    nt = np.array([len(TOK[x]) for x in T])
    c = (V / np.linalg.norm(V, axis=1, keepdims=True) * REF).sum(1)
    if s == "fid":
        d = c[:50]; lg = nt[:50] > 512
        res["fid"] = {"nonfinite": int((~np.isfinite(V)).sum()), "truncated": int(trunc), "docs_min": float(d.min()), "docs_mean": float(d.mean()),
                      "gt512_min": float(d[lg].min()), "q_min": float(c[50:].min()), "q_mean": float(c[50:].mean())}
        # Matryoshka: truncate + renormalise both sides
        res["fid"]["mrl"] = {}
        for k in (512, 256, 128):
            a = V[:, :k] / np.linalg.norm(V[:, :k], axis=1, keepdims=True); r = REF[:, :k] / np.linalg.norm(REF[:, :k], axis=1, keepdims=True)
            ck = (a * r).sum(1); res["fid"]["mrl"][k] = {"docs_min": float(ck[:50].min()), "q_min": float(ck[50:].min())}
    else:
        res["long"] = {"ntok": nt.tolist(), "cos": c.tolist(), "truncated": int(trunc), "min": float(c.min())}
    print(s, json.dumps(res[s]), flush=True)


def tput(name, docs, reps=2):
    for x in docs[:4]: embed(x)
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
if "longtput" in sets: tput("longtput", TJ["long"], reps=1)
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
