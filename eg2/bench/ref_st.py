"""fp32 reference: google/embeddinggemma-2 via sentence-transformers (CPU, float32, max_seq_length 8192), one text
per call, on the repo's public benchmark text only (data/corpus.json):
  fid  = first 50 corpus chunks (document prompt) + 10 queries (query prompt)
  long = 8 public long documents (consecutive corpus chunks joined, ~1.7k-8k tokens; eg2_ane.long_texts)
Writes results/ref-fid.vec.npy, ref-long.vec.npy, results/tokens.json (token ids for fid / long / all 256 docs /
queries, from the tokenizer.json copy; checked identical to the ST tokenizer).
usage (from eg2/): ../venv/bin/python bench/ref_st.py"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eg2_ane as E
from sentence_transformers import SentenceTransformer
torch.set_num_threads(8)
R = os.path.join(E.ROOT, "results")
tk = E.tokenizer(); C = E.corpus()
fid = E.fid_texts(C); lng = E.long_texts(tk, C)
docs = [E.DP + d for d in C["embed"]]; qs = [E.QP + q for q in C["queries"]]
st = SentenceTransformer(E.hf_dir(), device="cpu", model_kwargs={"dtype": torch.float32}); st.max_seq_length = 8192
allt = list(dict.fromkeys(fid + lng + docs + qs))
tok = {x: tk.encode(x).ids for x in allt}
mism = sum(st.tokenizer(x, add_special_tokens=True)["input_ids"] != tok[x] for x in allt)
print("tokenizer.json vs ST tokenizer mismatches:", mism, "of", len(allt), flush=True)
for name, T in (("fid", fid), ("long", lng)):
    t0 = time.time()
    V = np.stack([st.encode([x], convert_to_numpy=True, normalize_embeddings=True)[0] for x in T]).astype(np.float32)
    np.save(os.path.join(R, f"ref-{name}.vec.npy"), V)
    print(name, V.shape, "ntok", [len(tok[x]) for x in T][:8], "...", "%.0f s" % (time.time() - t0), flush=True)
json.dump({"tokens": tok, "fid": fid, "long": lng, "docs": docs, "queries": qs}, open(os.path.join(R, "tokens.json"), "w"))
nt = [len(tok[x]) for x in docs]
print("docs ntok min/mean/max", min(nt), sum(nt) / len(nt), max(nt), ">512:", sum(n > 512 for n in nt), ">1536:", sum(n > 1536 for n in nt))
nf = [len(tok[x]) for x in fid[:50]]; print("fid docs >512:", sum(n > 512 for n in nf), "max", max(nf))
