"""Device numerics of the vision package vs the exact fp32 torch graph on the SAME inputs (ST pixel_values from
vision/ref_mm.py), and the effect on the final embedding (fp32 text model fed the device soft tokens, vs ST).
usage: diag_vision.py CU PKG [--nlayers 16] [--B 1] [--only substr] [--save OUT.npz]
  CU in CPU_ONLY | CPU_AND_GPU | CPU_AND_NE. PKG .mlpackage or .mlmodelc. Prints load time, per-image soft-token cos
  (min over tokens), flattened cos, and end-to-end cos vs ST for img:/imgdoc: cases (vision error only)."""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eg2_vision as V
E = V.E
import coremltools as ct

args = [x for x in sys.argv[1:] if not x.startswith("--")]
fl = dict((x.split("=", 1) + [""])[:2] for x in sys.argv[1:] if x.startswith("--"))
cu = getattr(ct.ComputeUnit, args[0]); P = args[1]
NL = int(fl.get("--nlayers", 16)); B = int(fl.get("--B", 1)); only = fl.get("--only")
REF = os.path.join(V.ROOT, "results", "vision-ref"); meta = json.load(open(os.path.join(REF, "meta.json")))
WV = V.load_weights()
V.VNLAYERS = NL
ref32 = V.fold(V.VisionANE(WV).eval(), 1.0, "eps")
t0 = time.time()
m = ct.models.MLModel(P, compute_units=cu) if P.endswith(".mlpackage") else ct.models.CompiledMLModel(P, compute_units=cu)
print(f"load {os.path.basename(P)} {args[0]}: {time.time() - t0:.1f} s", flush=True)
BUF = {"pixels": np.zeros((B, V.NMAX, 768), np.float16), "pos": np.zeros((B, V.NMAX, 768), np.float16),
       "cos": np.zeros((B, V.NMAX, 64), np.float16), "sin": np.zeros((B, V.NMAX, 64), np.float16), "mask": np.zeros((B, V.NMAX), np.int32)}
WT = TK = TM = None
if NL == 16:
    WT = E.load_weights(); TABLE = WT["embed_tokens.weight"]; TM = {}
res = {}; lat = []
for name, mm in meta.items():
    if not name.startswith("img:") or (only and only not in name): continue
    R = np.load(os.path.join(REF, mm["file"])); pv, pid = R["pixel_values"][0], R["image_position_ids"][0]
    valid = (pid != -1).all(-1); n = int(valid.sum()); Hp = int(pid[valid][:, 1].max()) + 1; Wp = int(pid[valid][:, 0].max()) + 1
    d, ns = V.vision_inputs(WV, pv[:n], pid[:n], Hp, Wp)
    with torch.no_grad():
        o32 = ref32(*(torch.from_numpy(d[k]) for k in ("pixels", "pos", "cos", "sin", "mask")))[0, :ns].numpy()
    for k in BUF: BUF[k][...] = d[k][0]
    t1 = time.time(); oA = m.predict(BUF)["soft"][0, :ns].astype(np.float32); lat.append(time.time() - t1)
    tc = (oA * o32).sum(1) / np.linalg.norm(oA, axis=1) / np.linalg.norm(o32, axis=1)
    fc = float((oA * o32).sum() / np.linalg.norm(oA) / np.linalg.norm(o32))
    r = {"tok_min": float(tc.min()), "tok_mean": float(tc.mean()), "flat": fc, "nonfinite": int((~np.isfinite(oA)).sum()),
         "absmax": float(np.abs(o32).max())}
    if TM is not None:
        for tag in ("img", "imgdoc"):
            R2 = np.load(os.path.join(REF, meta[f"{tag}:{name[4:]}"]["file"])); ids = R2["input_ids"][0].tolist(); S = len(ids)
            if S not in TM: TM.clear(); TM[S] = E.EG2(WT, S, "embeds").eval()
            e = V.sequence_embeds(ids, [oA], TABLE)
            with torch.no_grad(): v = TM[S](torch.from_numpy(e)[None], torch.ones(1, S, dtype=torch.int32))[0].numpy()
            r[f"e2e_{tag}"] = float(v @ R2["vec"])
    res[name] = r
    print(name, json.dumps(r), flush=True)
k = list(res.values())
print(f"DIAGV {os.path.basename(P)} {args[0]} nl={NL}: tok_min {min(r['tok_min'] for r in k):.6f} flat_min {min(r['flat'] for r in k):.6f} "
      f"nonfinite {sum(r['nonfinite'] for r in k)}" + (f" | e2e img min {min(r['e2e_img'] for r in k):.6f} imgdoc min {min(r['e2e_imgdoc'] for r in k):.6f}" if TM is not None else "")
      + f" | predict median {np.median(lat)*1000:.1f} ms", flush=True)
if "--save" in fl: json.dump(res, open(fl["--save"], "w"), indent=0)
