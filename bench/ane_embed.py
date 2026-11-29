"""Minimal ANE embedder: tokenise, route to the smallest bucket that fits, pad + mask, predict on CPU_AND_NE.

    from ane_embed import ANEEmbedder
    e = ANEEmbedder("pkg/c", "path/to/tokenizer.json")       # loads every pkg/c/eg-<S>.mlmodelc
    v = e.embed_query("how to run tests")                       # (768,) float32, L2-normalised
    V = e.embed_documents(["...", "..."])                       # (n, 768)

CLI: python bench/ane_embed.py MODEL_DIR TOKENIZER_JSON "query text" ["more text" ...]

Imports only numpy, coremltools and the Rust `tokenizers` library (no torch or transformers needed).
"""
import glob, os, re, sys
import numpy as np
import coremltools as ct
from tokenizers import Tokenizer

DOC_PREFIX = "title: none | text: "
QUERY_PREFIX = "task: search result | query: "


class ANEEmbedder:
    def __init__(self, model_dir, tokenizer_json, compute_units="CPU_AND_NE"):
        # CPU_AND_NE must be explicit: ALL routes this model to the GPU (12-15 GB RSS, no ANE)
        cu = getattr(ct.ComputeUnit, compute_units)
        paths = glob.glob(os.path.join(model_dir, "eg-*.mlmodelc"))
        if not paths:
            raise FileNotFoundError(f"no eg-<S>.mlmodelc in {model_dir}")
        self.models = {int(re.search(r"eg-(\d+)\.mlmodelc", p).group(1)): ct.models.CompiledMLModel(p, compute_units=cu)
                       for p in paths}
        self.buckets = sorted(self.models)
        self.tk = Tokenizer.from_file(tokenizer_json)
        # Persistent per-bucket input buffers, filled in place. Core ML releases the previous input on a background
        # queue; if that drops the last reference to a numpy array, it is freed without the GIL -> SIGSEGV.
        self.bufs = {S: (np.zeros((1, S), np.int32), np.zeros((1, S), np.int32)) for S in self.buckets}

    def _embed_ids(self, ids):
        n = len(ids)
        S = next((b for b in self.buckets if b >= n), None)
        if S is None:
            raise ValueError(f"input is {n} tokens; the largest bucket is {self.buckets[-1]} (add a bigger bucket)")
        x, am = self.bufs[S]
        x[:] = 0; am[:] = 0; x[0, :n] = ids; am[0, :n] = 1
        v = np.array(self.models[S].predict({"input_ids": x, "attention_mask": am})["embedding"][0], np.float32)
        return v / np.linalg.norm(v)  # the in-graph L2 norm runs in fp16; renormalise in fp32

    def embed(self, text):
        return self._embed_ids(self.tk.encode(text).ids)

    def embed_query(self, q):
        return self.embed(QUERY_PREFIX + q)

    def embed_documents(self, docs, title="none"):
        return np.stack([self.embed(f"title: {title} | text: {d}") for d in docs])


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    e = ANEEmbedder(sys.argv[1], sys.argv[2])
    for t in sys.argv[3:]:
        v = e.embed_query(t)
        print(f"{t!r}: {len(e.tk.encode(QUERY_PREFIX + t).ids)} tokens, norm {np.linalg.norm(v):.4f}, v[:4] {np.round(v[:4], 5)}")
