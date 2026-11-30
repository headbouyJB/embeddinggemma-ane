"""Vision speed + batch validation. Fresh process per call so load time = first/cached load.
usage: vbench.py CU PKG.mlmodelc B OUT.json [--ref-cu=CPU_ONLY] [--reps=3] [--resize=torch|pil]   (flags use the = form)
- load time; warm predict latency at batch B (median over reps x batches)
- images/s: vision only, and end to end (decode + resize + fill + vision + text bucket) for the 21 test images
- batch check: every slot of a B-batch vs the same image alone in slot 0 (same package, same CU) and vs --ref-cu"""
import sys, os, json, time, resource, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "server")); sys.path.insert(0, HERE)
import eg2_mm as MM, cases as K
import coremltools as ct
from tokenizers import Tokenizer

args = [a for a in sys.argv[1:] if not a.startswith("--")]
fl = dict((a.split("=", 1) + [""])[:2] for a in sys.argv[1:] if a.startswith("--"))
CUN, P, B, OUT = args[0], args[1], int(args[2]), args[3]
CU = getattr(ct.ComputeUnit, CUN); reps = int(fl.get("--reps", 3)); RS = fl.get("--resize") or "torch"   # image resize backend
if RS not in ("torch", "pil"): sys.exit(f"--resize must be torch or pil, got {RS!r} (use the --resize=pil form)")
if any(a in ("--resize", "--ref-cu", "--reps") for a in sys.argv[1:]): sys.exit("flags take the = form, e.g. --resize=pil")
W = os.path.join(ROOT, "weights"); post = np.load(os.path.join(W, "vision_pos_f32.npy"), mmap_mode="r")
table = np.load(os.path.join(W, "embed_f16.npy"), mmap_mode="r"); tk = Tokenizer.from_file(os.path.join(W, "tokenizer.json"))
res = {"cu": CUN, "pkg": os.path.basename(P), "B": B, "resize": RS}
t0 = time.perf_counter(); m = ct.models.CompiledMLModel(P, compute_units=CU); res["load_s"] = time.perf_counter() - t0
buf = MM.new_vision_buffers(B)
files = K.images()
pre = []
t0 = time.perf_counter()
for f in files:
    pre.append(MM.preprocess(MM.decode(open(os.path.join(K.DATA, f), "rb").read()), RS))
res["preprocess_ms_per_image"] = (time.perf_counter() - t0) / len(files) * 1000
# batch slot validation
def run(batch):
    ns = [MM.fill_vision(buf, b, *x, post) for b, x in enumerate(batch)]
    for b in range(len(batch), B):
        MM.fill_vision(buf, b, *batch[0], post)   # pad the batch with a real image (never all-padding rows)
    o = m.predict(buf)["soft"]
    return [np.array(o[b, :n], np.float32) for b, n in enumerate(ns)]
single = []
for x in pre:
    ns = MM.fill_vision(buf, 0, *x, post)
    for b in range(1, B): MM.fill_vision(buf, b, *x, post)
    single.append(np.array(m.predict(buf)["soft"][0, :ns], np.float32))
cs = []
for i in range(0, len(pre), B):
    outs = run(pre[i:i + B])
    for j, o in enumerate(outs):
        s = single[i + j]; cs.append(float((o * s).sum() / np.linalg.norm(o) / np.linalg.norm(s)))
res["slot_vs_slot0_min_cos"] = min(cs)
if "--ref-cu" in fl:
    mr = ct.models.CompiledMLModel(P, compute_units=getattr(ct.ComputeUnit, fl["--ref-cu"]))
    cr = []
    for i in range(0, len(pre), B):
        bt = pre[i:i + B]; ns = [MM.fill_vision(buf, b, *x, post) for b, x in enumerate(bt)]
        for b in range(len(bt), B): MM.fill_vision(buf, b, *bt[0], post)
        oa = m.predict(buf)["soft"]; orf = mr.predict(buf)["soft"]
        for b, n in enumerate(ns):
            a = oa[b, :n].astype(np.float32).ravel(); r = orf[b, :n].astype(np.float32).ravel()
            cr.append(float(a @ r / np.linalg.norm(a) / np.linalg.norm(r)))
    res[f"flat_cos_vs_{fl['--ref-cu']}_min"] = min(cr); del mr
# warm vision-only throughput: full batches
lat = []
for _ in range(reps):
    for i in range(0, len(pre) - B + 1, B):
        for b, x in enumerate(pre[i:i + B]): MM.fill_vision(buf, b, *x, post)
        t = time.perf_counter(); m.predict(buf); lat.append(time.perf_counter() - t)
res["predict_ms_median"] = float(np.median(lat) * 1000)
res["vision_images_per_s"] = B / float(np.median(lat))
# end to end, one image at a time through slot 0 (+ text bucket), document prompt
tm = {}
def text_vec(ids, softs):
    n = len(ids); S = next(s for s in (384, 512, 640) if s >= n)
    if S not in tm:
        tm[S] = (ct.models.CompiledMLModel(os.path.join(ROOT, "pkg", "c", f"eg2-{S}.mlmodelc"), compute_units=ct.ComputeUnit.CPU_AND_NE),
                 np.zeros((1, S, 512), np.float16), np.zeros((1, S), np.int32))
    mm, e, am = tm[S]; MM.sequence_embeds(ids, softs, table, e[0]); am[:] = 0; am[0, :n] = 1
    return mm.predict({"embeds": e, "attention_mask": am})["embedding"]
text_vec(tk.encode(MM.render([("text", K.DP), ("image", 0)], [256])).ids, [np.zeros((256, 512), np.float32)])  # warm
raw = [open(os.path.join(K.DATA, f), "rb").read() for f in files]
t0 = time.perf_counter()
for _ in range(reps):
    for i in range(0, len(raw), B):
        chunk = [MM.preprocess(MM.decode(r), RS) for r in raw[i:i + B]]
        softs = run(chunk)
        for s in softs:
            text_vec(tk.encode(MM.render([("text", K.DP), ("image", 0)], [len(s)])).ids, [s])
res["e2e_images_per_s"] = reps * len(raw) / (time.perf_counter() - t0)
res["ru_maxrss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
json.dump(res, open(OUT, "w"), indent=1)
print("VBENCH", json.dumps(res), flush=True)
