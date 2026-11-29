"""Check bench/ane_embed.py against bench/ane_bench.py and the fp32 reference on the 60 fidelity texts.
usage: embed_check.py MODEL_DIR TOKENIZER_JSON BENCH_VEC_NPY   (BENCH_VEC_NPY = OUTPREFIX.vec.npy of an ane_bench run)
Writes results/embed_check.json."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ane_embed import ANEEmbedder
here = os.path.dirname(os.path.abspath(__file__))
md, tj, bv = sys.argv[1:4]
C = json.load(open(os.path.join(here, "../data/corpus.json")))
e = ANEEmbedder(md, tj)
V = np.stack([e.embed_documents([d])[0] for d in C["embed"][:50]] + [e.embed_query(q) for q in C["queries"]])
B = np.load(bv); B = B / np.linalg.norm(B, axis=1, keepdims=True)
R = np.load(os.path.join(here, "../results/ref-st-cpu-fp32.vec.npy"))
cb, cr = (V * B).sum(1), (V * R).sum(1)
res = {"vs_ane_bench_min": float(cb.min()), "vs_ref_docs_min": float(cr[:50].min()), "vs_ref_queries_min": float(cr[50:].min())}
os.makedirs(os.path.join(here, "../results"), exist_ok=True)
json.dump(res, open(os.path.join(here, "../results/embed_check.json"), "w"), indent=1); print("EMBED_CHECK", json.dumps(res))
