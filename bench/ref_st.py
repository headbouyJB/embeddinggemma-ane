"""Reference vectors: sentence-transformers on CPU in fp32 (eager attention), one text per call, L2-normalised.
Writes results/ref-st-cpu-fp32.vec.npy (60 x 768: the first 50 corpus chunks with the document prompt, then the
10 queries with the query prompt) and results/ref-st-cpu-fp32.ntok.json (token count per text).
usage: bench/ref_st.py"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eg_ane as E
torch.set_num_threads(4)
st = E.load_st()
T = E.fid_texts()
V = np.stack([st.encode([t], normalize_embeddings=True, convert_to_numpy=True)[0] for t in T]).astype(np.float32)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"); os.makedirs(out, exist_ok=True)
np.save(os.path.join(out, "ref-st-cpu-fp32.vec.npy"), V)
json.dump([min(len(st.tokenizer(t)["input_ids"]), st.max_seq_length) for t in T], open(os.path.join(out, "ref-st-cpu-fp32.ntok.json"), "w"))
print("saved", V.shape, "nonfinite", int((~np.isfinite(V)).sum()))
