"""End-to-end check of the SERVING path (server/eg2_mm.py: decode, resize, patches, client-side RoPE / position
embeddings, vision package, soft-token injection, existing text buckets) vs the ST fp32 reference, from raw image files.
Also: text-only fid set through the same code vs ST and, if present, vs the text build's router vectors (results/router-NE.fid.vec.npy),
and the doc-image retrieval first look (ranks of the relevant page for 20 text queries, fp32 ST vs this path).
usage: e2e_ane.py VISION_CU VISION.mlmodelc OUT.json [--resize=torch|pil] [--text-cu=CPU_AND_NE] [--mincos=0.9999]
(flags take the = form only)
The last line is "CHECK ok" or "CHECK FAILED" (exit status 1); the router comparison is skipped when that file is absent."""
import sys, os, json, time, resource, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "server")); sys.path.insert(0, HERE)
import eg2_mm as MM, cases as K
import coremltools as ct
from tokenizers import Tokenizer

args = [a for a in sys.argv[1:] if not a.startswith("--")]
fl = dict((a.split("=", 1) + [""])[:2] for a in sys.argv[1:] if a.startswith("--"))
if any(a.startswith("--") and "=" not in a for a in sys.argv[1:]) or len(args) != 3:
    sys.exit("usage: e2e_ane.py VISION_CU VISION.mlmodelc OUT.json [--resize=torch|pil] [--text-cu=CU] [--mincos=C]; "
             "flags take the = form, e.g. --mincos=0.9999")
VCU = getattr(ct.ComputeUnit, args[0]); VP = args[1]; OUT = args[2]
TCU = getattr(ct.ComputeUnit, fl.get("--text-cu", "CPU_AND_NE")); RS = fl.get("--resize", "torch")
REF = os.path.join(ROOT, "results", "vision-ref"); meta = json.load(open(os.path.join(REF, "meta.json")))
W = os.path.join(ROOT, "weights")
tk = Tokenizer.from_file(os.path.join(W, "tokenizer.json"))
table = np.load(os.path.join(W, "embed_f16.npy"), mmap_mode="r"); post = np.load(os.path.join(W, "vision_pos_f32.npy"), mmap_mode="r")
BUCKETS = [64, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1536]
tm, tb = {}, {}
t0 = time.time()
vms = [ct.models.CompiledMLModel(x, compute_units=VCU) for x in MM.vision_paths(VP)]; vload = time.time() - t0
vbuf = MM.new_vision_buffers(1)
lat_v, lat_t = [], []


def text_vec(ids, softs):
    n = len(ids); S = next(b for b in BUCKETS if b >= n)
    if S not in tm:
        tm[S] = ct.models.CompiledMLModel(os.path.join(ROOT, "pkg", "c", f"eg2-{S}.mlmodelc"), compute_units=TCU)
        tb[S] = (np.zeros((1, S, 512), np.float16), np.zeros((1, S), np.int32))
    e, am = tb[S]
    MM.sequence_embeds(ids, softs, table, e[0]); am[:] = 0; am[0, :n] = 1
    t = time.perf_counter(); v = np.array(tm[S].predict({"embeds": e, "attention_mask": am})["embedding"][0], np.float64); lat_t.append(time.perf_counter() - t)
    return v / np.linalg.norm(v)


cache = {}


def soft(fname):
    if fname not in cache:
        im = MM.decode(open(os.path.join(K.DATA, fname), "rb").read())
        p, Hp, Wp = MM.preprocess(im, RS)
        n = MM.fill_vision(vbuf, 0, p, Hp, Wp, post)
        t = time.perf_counter(); cache[fname] = MM.run_vision(vms, vbuf, n); lat_v.append(time.perf_counter() - t)
    return cache[fname]


def embed(parts, prompt):
    rp = ([("text", prompt)] if prompt else []) + list(parts)
    softs = [soft(v) for k, v in rp if k == "image"]
    ids = tk.encode(MM.render(rp, [len(s) for s in softs])).ids
    return text_vec(ids, softs), ids


res = {"vision_load_s": vload, "cases": {}}
for name, mm in meta.items():
    R = np.load(os.path.join(REF, mm["file"]))
    v, ids = embed([tuple(p) for p in mm["parts"]], mm["prompt"])
    res["cases"][name] = {"cos": float(v @ R["vec"].astype(np.float64)), "tok_ok": ids == R["input_ids"][0].tolist(), "ntok": len(ids)}
groups = {}
for name, r in res["cases"].items():
    g = name.split(":")[0]; groups.setdefault(g, []).append(r["cos"])
res["groups"] = {g: {"min": min(c), "mean": float(np.mean(c)), "n": len(c)} for g, c in groups.items()}
res["tok_ok"] = sum(r["tok_ok"] for r in res["cases"].values())
# text-only: fid through the same text path
TJ = json.load(open(os.path.join(ROOT, "results", "tokens.json")))
REFF = np.load(os.path.join(ROOT, "results", "ref-fid.vec.npy"))
tv = np.stack([text_vec(TJ["tokens"][x], []) for x in TJ["fid"]])
cr = (tv * REFF).sum(1)
res["text_fid"] = {"vs_st_docs_min": float(cr[:50].min()), "vs_st_q_min": float(cr[50:].min())}
RNE_P = os.path.join(ROOT, "results", "router-NE.fid.vec.npy")   # written by the router benchmark (bench/ane_bench.py) only
if os.path.exists(RNE_P):
    RNE = np.load(RNE_P); cb = (tv * RNE).sum(1) / np.linalg.norm(RNE, axis=1)
    res["text_fid"].update({"vs_textbuild_min": float(cb.min()),
                            "max_abs_vs_textbuild": float(np.abs(tv - RNE / np.linalg.norm(RNE, axis=1, keepdims=True)).max())})
# doc retrieval first look
qv_ref = np.load(os.path.join(REF, "docq.vec.npy"))
docs = K.DOC_IMAGES
dv = np.stack([embed([("image", f)], K.DP)[0] for f in docs])
dref = np.stack([np.load(os.path.join(REF, meta[f"imgdoc:{f}"]["file"]))["vec"] for f in docs]).astype(np.float64)
qv = np.stack([text_vec(tk.encode(K.QP + q).ids, []) for q, _ in K.DOC_QUERIES])
ret = []
for (q, gold), a, b in zip(K.DOC_QUERIES, qv, qv_ref):
    sa = dv @ a; sb = dref @ b
    ra = int((sa > sa[docs.index(gold)]).sum()) + 1; rb = int((sb > sb[docs.index(gold)]).sum()) + 1
    ret.append({"q": q, "gold": gold, "rank_ane": ra, "rank_st": rb, "top_ane": docs[int(sa.argmax())], "score_gold": float(sa[docs.index(gold)])})
res["retrieval"] = ret
res["retrieval_summary"] = {k: {"r@1": float(np.mean([r[f"rank_{k}"] == 1 for r in ret])), "mrr": float(np.mean([1 / r[f"rank_{k}"] for r in ret]))} for k in ("ane", "st")}
res["lat_vision_ms_median"] = float(np.median(lat_v) * 1000); res["lat_text_ms_median"] = float(np.median(lat_t) * 1000)
res["ru_maxrss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("cases", "retrieval")}, indent=1))
for r in ret:
    print(f"  {r['rank_ane']} / {r['rank_st']}  {r['q']!r} -> gold {r['gold']} (top: {r['top_ane']})")
# one verdict line: every image/mixed group and the text set within MINCOS (default 0.9999) of sentence-transformers fp32
MINCOS = float(fl.get("--mincos", "0.9999"))
worst = min([g["min"] for g in res["groups"].values()] + [res["text_fid"]["vs_st_docs_min"], res["text_fid"]["vs_st_q_min"]])
ok = worst >= MINCOS and res["tok_ok"] == len(res["cases"])
print(f"CHECK {'ok' if ok else 'FAILED'}: min cosine to sentence-transformers fp32 {worst:.6f} (threshold {MINCOS}), "
      f"token ids identical {res['tok_ok']}/{len(res['cases'])}")
sys.exit(0 if ok else 1)
