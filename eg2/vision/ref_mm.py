"""fp32 reference for the EG2 image / mixed path via sentence-transformers (CPU, float32), one input per call.
Records, per case: the ST embedding and the exact model inputs ST produced (input_ids, attention_mask, pixel_values,
image_position_ids) plus the vision-tower output and the embed_vision output (for layer diagnosis).
Also the doc-retrieval first look (text queries via ST with the query prompt; doc images with the document prompt).
usage (from eg2/): ../venv/bin/python vision/ref_mm.py results/vision-ref   (needs Pillow and torchvision as well)"""
import sys, os, time, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cases as K
from PIL import Image
from sentence_transformers import SentenceTransformer

torch.set_num_threads(8)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
import eg2_ane as E   # only for hf_dir(): the pinned model snapshot
HF = E.hf_dir()
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
st = SentenceTransformer(HF, device="cpu", model_kwargs={"dtype": torch.float32}); st.max_seq_length = 8192
tr = st[0]; M = tr.model
print("model", type(M).__name__, "processor", type(tr.processor).__name__, "image_processor", type(tr.processor.image_processor).__name__, flush=True)
CAP = {}


# ST calls model.forward directly (no module hooks), so the inputs are recorded from st.preprocess()
M.vision_tower.register_forward_hook(lambda m, a, o: CAP.__setitem__("vision_last", o.last_hidden_state.detach().clone()))
M.embed_vision.register_forward_hook(lambda m, a, o: CAP.__setitem__("soft", o.detach().clone()))


def load(f):
    im = Image.open(os.path.join(K.DATA, f)); im.load(); return im


def st_input(parts):
    if len(parts) == 1 and parts[0][0] == "image":
        return load(parts[0][1])
    if len(parts) == 2 and {p[0] for p in parts} == {"text", "image"}:
        return {p[0]: (load(p[1]) if p[0] == "image" else p[1]) for p in parts}   # dict order = part order
    # general ordered list -> one structured user message
    content = [{"type": "text", "text": p[1]} if p[0] == "text" else {"type": "image", "image": load(p[1])} for p in parts]
    return [{"role": "user", "content": content}]


meta = {}
for name, parts, prompt in K.cases():
    CAP.clear(); t0 = time.time()
    x = st_input(parts)
    f = st.preprocess([x], prompt=prompt)
    for k in ("input_ids", "attention_mask", "pixel_values", "image_position_ids"):
        if k in f: CAP[k] = f[k]
    v = st.encode([x], prompt=prompt, convert_to_numpy=True, normalize_embeddings=True)[0].astype(np.float32)
    d = {k: (x.float().numpy() if x.is_floating_point() else x.numpy()) for k, x in CAP.items()}
    d["vec"] = v
    fn = name.replace(":", "__").replace("/", "_")
    np.savez(os.path.join(OUT, fn + ".npz"), **d)
    ids = d["input_ids"][0]
    meta[name] = {"file": fn + ".npz", "parts": parts, "prompt": prompt, "ntok": int(ids.shape[0]),
                  "n_image_tokens": int((ids == 258880).sum()), "head": ids[:12].tolist(), "tail": ids[-4:].tolist(),
                  "pixel_values": list(d["pixel_values"].shape) if "pixel_values" in d else None, "s": round(time.time() - t0, 2)}
    print(name, meta[name]["ntok"], meta[name]["n_image_tokens"], meta[name]["head"], meta[name]["tail"], meta[name]["s"], "s", flush=True)

# doc retrieval first look (fp32 reference ranking)
qv = st.encode([q for q, _ in K.DOC_QUERIES], prompt=K.QP, convert_to_numpy=True, normalize_embeddings=True, batch_size=1)
np.save(os.path.join(OUT, "docq.vec.npy"), qv.astype(np.float32))
# text-only controls: same queries also as plain text docs? (we keep the 10 public fid queries via the text build)
json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
print("done", len(meta), "cases")
