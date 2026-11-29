"""Pre-tokenise every benchmark text with the HF tokenizer (same as sentence-transformers) -> results/tokens.json.
Run as a separate step so the benchmark process loads only coremltools and numpy (no torch/transformers).
Also records tokenisation cost per text."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eg_ane as E
from transformers import AutoTokenizer
tk = AutoTokenizer.from_pretrained(E.MODEL); C = E.corpus()
T = E.fid_texts(C) + [E.DP + d for d in C["embed"]] + [E.QP + q for q in C["queries"]]
t0 = time.perf_counter(); tok = {x: tk(x)["input_ids"] for x in T}; dt = time.perf_counter() - t0
docs = [E.DP + d for d in C["embed"]]
out = {"tokens": tok, "fid": E.fid_texts(C), "docs": docs, "queries": [E.QP + q for q in C["queries"]],
       "tokenize_ms_per_text": dt * 1000 / len(tok), "doc_tokenize_ms_mean": None}
t0 = time.perf_counter(); [tk(x)["input_ids"] for x in docs]; out["doc_tokenize_ms_mean"] = (time.perf_counter() - t0) * 1000 / len(docs)
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../results"), exist_ok=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../results/tokens.json"), "w"))
print("texts", len(tok), "doc tokenise ms mean %.3f" % out["doc_tokenize_ms_mean"])
