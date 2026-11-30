"""Phase 1: our fp32 port of the EG2 image path vs the sentence-transformers fp32 reference (vision/ref_mm.py output).
Per case:
  tok   : our rendered string + tokenizer.json == ST input_ids
  prep  : our preprocessing (PIL backend and torchvision backend) vs ST pixel_values (max |diff|, share of pixels differing)
  soft  : our vision tower (pool-group order, padded to 2520 + mask) on ST's pixel_values vs ST's embed_vision output
  vec   : end to end with ST's pixels (port check) and with our own preprocessing (PIL / torch), exact length S and
          padded to a text bucket (mask) -> cosine to the ST embedding
usage: python vision/probe_mm.py REFDIR [--pad 384,512,...] [--stats] [--only substr] [--fp16sim] [--ftz]"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eg2_vision as V
E = V.E
from PIL import Image

torch.set_num_threads(8)
args = [a for a in sys.argv[1:] if not a.startswith("--")]
fl = dict((a.split("=", 1) + [""])[:2] for a in sys.argv[1:] if a.startswith("--"))
REF = args[0]; meta = json.load(open(os.path.join(REF, "meta.json")))
BUCKETS = [int(x) for x in fl.get("--pad", "384,512,640,1024").split(",")]
E.FP16SIM = "--fp16sim" in fl; E.FTZ = "--ftz" in fl
if "--stats" in fl: E.STATS = {}
WT = E.load_weights(); WV = V.load_weights(); tk = E.tokenizer()
TABLE = WT["embed_tokens.weight"]                       # fp32 copy of the bf16 table (as ST fp32)
vis = V.fold(V.VisionANE(WV).eval(), 1.0, pool=fl.get("--pool", "eps"))
HAVE_TV = True   # 'torch' backend = plain torch F.interpolate (bit-identical to torchvision)
text_cache = {}


def text_model(S):
    if S not in text_cache:
        text_cache.clear(); text_cache[S] = E.EG2(WT, S, "embeds").eval()
    return text_cache[S]


def run_text(ids, softs, S=None):
    e = V.sequence_embeds(ids, softs, TABLE)
    n = len(ids); S = S or n
    x = torch.zeros(1, S, 512); x[0, :n] = torch.from_numpy(e)
    am = torch.zeros(1, S, dtype=torch.int32); am[0, :n] = 1
    with torch.no_grad():
        return text_model(S)(x, am)[0].numpy()


def soft_from(patches, pos, Hp, Wp):
    d, n = V.vision_inputs(WV, patches, pos, Hp, Wp)
    with torch.no_grad():
        o = vis(*(torch.from_numpy(d[k]) for k in ("pixels", "pos", "cos", "sin", "mask")))[0].numpy()
    return o[:n]


def cos(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


rows = []
only = fl.get("--only")
for name, m in meta.items():
    if only and only not in name: continue
    t0 = time.time()
    R = np.load(os.path.join(REF, m["file"]))
    ref = R["vec"]; ids_st = R["input_ids"][0].tolist()
    parts = [tuple(p) for p in m["parts"]]; prompt = m["prompt"]
    imgs = [Image.open(os.path.join(V.HERE, "data", p[1])) for p in parts if p[0] == "image"]
    for im in imgs: im.load()
    # ST pixels per image (batch dim = images in order)
    pv = R["pixel_values"]; pid = R["image_position_ids"]
    st_imgs = []
    for j in range(pv.shape[0]):
        valid = (pid[j] != -1).all(-1); n = int(valid.sum())
        Hp = int(pid[j][valid][:, 1].max()) + 1; Wp = int(pid[j][valid][:, 0].max()) + 1
        st_imgs.append((pv[j][:n], pid[j][:n], Hp, Wp))
    ntoks = [Hp * Wp // 9 for _, _, Hp, Wp in st_imgs]
    ids = tk.encode(V.render(parts, prompt, ntoks)).ids
    r = {"case": name, "ntok": len(ids_st), "tok_ok": ids == ids_st}
    # preprocessing
    for be in (["pil", "torch"] if HAVE_TV else ["pil"]):
        mx, fr = 0.0, 0.0
        ours = []
        for im, (sp, spos, Hp, Wp) in zip(imgs, st_imgs):
            p, pos, h, w = V.preprocess(im, be); ours.append((p, pos, h, w))
            if (h, w) != (Hp, Wp) or not np.array_equal(pos, spos):
                mx = float("inf"); continue
            dd = np.abs(p - sp); mx = max(mx, float(dd.max())); fr = max(fr, float((dd > 1e-7).mean()))
        r[f"prep_{be}_maxdiff"] = mx; r[f"prep_{be}_frac"] = fr
        r[f"_ours_{be}"] = ours
    # vision tower on ST pixels vs ST soft tokens
    softs = [soft_from(*x) for x in st_imgs]
    S_soft = R["soft"].reshape(-1, 512)
    O = np.concatenate(softs, 0)
    tc = (O * S_soft).sum(1) / np.linalg.norm(O, axis=1) / np.linalg.norm(S_soft, axis=1)
    r["soft_cos_min"] = float(tc.min()); r["soft_maxabs"] = float(np.abs(O - S_soft).max()); r["soft_absmax"] = float(np.abs(S_soft).max())
    # end to end
    r["vec_stpix"] = cos(run_text(ids_st, softs), ref)
    Sb = next((b for b in BUCKETS if b >= len(ids_st)), None)
    if Sb: r[f"vec_stpix_pad{Sb}"] = cos(run_text(ids_st, softs, Sb), ref)
    for be in (["pil", "torch"] if HAVE_TV else ["pil"]):
        ours = r.pop(f"_ours_{be}")
        so = [soft_from(*x) for x in ours]
        ids_o = tk.encode(V.render(parts, prompt, [x.shape[0] for x in so])).ids
        r[f"vec_{be}"] = cos(run_text(ids_o, so), ref)
    r["s"] = round(time.time() - t0, 1)
    rows.append(r)
    print(json.dumps(r), flush=True)

print("\nSUMMARY", len(rows), "cases")
for k in [k for k in rows[0] if k not in ("case", "s", "ntok")]:
    vals = [r[k] for r in rows if k in r]
    if isinstance(vals[0], bool):
        print(f"  {k}: {sum(vals)}/{len(vals)} true")
    else:
        print(f"  {k}: min {min(vals):.8f} max {max(vals):.8f}")
for grp in ("img:", "imgdoc:", "mix:"):
    g = [r["vec_stpix"] for r in rows if r["case"].startswith(grp)]
    if g: print(f"  vec_stpix {grp} min {min(g):.8f} (n={len(g)})")
if E.STATS is not None:
    ks = sorted(k for k in E.STATS if not k.endswith(".q001"))
    json.dump(E.STATS, open(os.path.join(REF, "..", "vision-stats.json"), "w"), indent=0)
    for pref in ["vembed", "vpool", "vsoft", "vembnorm.in"] + [f"V{i}.res2" for i in range(16)]:
        if pref in E.STATS: print(f"  max|{pref}| = {E.STATS[pref]:.1f}")
