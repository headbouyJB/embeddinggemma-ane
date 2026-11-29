"""Convert EmbeddingGemma-300M to a Core ML mlprogram (fp16 compute, ANE target).
usage: convert.py OUT.mlpackage SHAPE [--alpha A] [--rc C] [--q8] [--fp32]
  SHAPE = fixed length (e.g. 512) | enum:64,512,1024,2048 (EnumeratedShapes) | range:1-2048 (RangeDim)
  Defaults = the final ANE-safe graph: --alpha 0.0625 --rc 0.0078125 --norm plain --beta auto:128 --beta-v 1 --gelu tanh.
  The prior/naive graph (erjigit-equivalent numerics) = --alpha 1 --rc 1 --norm plain --beta 1 --gelu op.
"""
import argparse, sys, os, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eg_ane as E
E.NLAYERS = int(os.environ.get("NLAYERS", 24))
import coremltools as ct

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("shape")
ap.add_argument("--alpha", type=float, default=1 / 16); ap.add_argument("--rc", type=float, default=1 / 128)
ap.add_argument("--q8", action="store_true"); ap.add_argument("--norm", default="plain"); ap.add_argument("--smax", default="plain"); ap.add_argument("--fp32", action="store_true"); ap.add_argument("--beta", default="auto:128"); ap.add_argument("--beta-v", default="1"); ap.add_argument("--gelu", default="tanh"); ap.add_argument("--ext", action="store_true"); ap.add_argument("--local", type=int, default=0)
a = ap.parse_args()

# coremltools 9.0 _cast fails on numpy-2 one-element arrays; this replacement takes the single element explicitly.
# _cast_fixed is a modified copy of coremltools.converters.mil.frontend.torch.ops._cast (coremltools 9.0),
# Copyright (c) 2020-2023, Apple Inc. All rights reserved. BSD-3-Clause; full notice in NOTICE.
import coremltools.converters.mil.frontend.torch.ops as _O
from coremltools.converters.mil import Builder as _mb
def _cast_fixed(context, node, dtype, dtype_name):
    x = _O._get_inputs(context, node, expected=1)[0]
    if x.can_be_folded_to_const():
        v = x.val
        res = x if isinstance(v, dtype) else _mb.const(val=dtype(np.asarray(v).reshape(-1)[0].item()), name=node.name)
    elif len(x.shape) > 0:
        res = _mb.cast(x=_mb.squeeze(x=x, name=node.name + "_item"), dtype=dtype_name, name=node.name)
    else:
        res = _mb.cast(x=x, dtype=dtype_name, name=node.name)
    context.add(res, node.name)
_O._cast = _cast_fixed

t0 = time.time()
st = E.load_st(); tk = st.tokenizer
fixed = a.shape.isdigit()
S = int(a.shape) if fixed else None
E.RC = a.rc; E.NORM = a.norm; E.SMAX = a.smax; E.GELU = a.gelu; E.LOCAL_BQ = a.local
CHK = [E.QP + E.corpus()["queries"][0], E.DP + " ".join(E.corpus()["embed"][14].split())]
# ST reference BEFORE folding: fold_scales mutates the shared torch Linear weights in place
REFV = [st.encode([x], normalize_embeddings=True)[0] if len(tk(x)["input_ids"]) <= (S or 2048) else None for x in CHK]
beta = E.calib_beta(st, float(a.beta[5:] or 32)) if a.beta.startswith("auto:") else float(a.beta)
bv = E.calib_beta(st, float(a.beta_v[5:] or 32), key="v") if a.beta_v.startswith("auto:") else float(a.beta_v)
print("beta", beta, "beta_v", bv, flush=True)
m = (E.EGX(st, seq=None) if a.ext else E.EG(st, seq=S)).eval(); E.fold_scales(m, a.alpha, beta, bv)
# exactness check of the folded fp32 torch rewrite vs sentence-transformers (padded to the bucket if fixed)
for txt, r in zip(CHK, REFV):
    if r is None: continue
    e = tk(txt, padding="max_length" if fixed else False, truncation=True, max_length=S or 2048, return_tensors="pt")
    xi = () if not a.ext else tuple(torch.tensor(v) for v in E.ext_inputs(int(e["attention_mask"].sum()), e["input_ids"].shape[1]).values())
    with torch.no_grad(): v = m(e["input_ids"], e["attention_mask"], *xi)[0].numpy()
    print(f"rewrite vs ST cos = {float(v @ r):.6f} (ntok {len(tk(txt)['input_ids'])})", flush=True)
trace_len = S or 512
ids = torch.randint(10, 1000, (1, trace_len), dtype=torch.int32); am = torch.ones((1, trace_len), dtype=torch.int32)
xin = tuple(torch.tensor(v) for v in E.ext_inputs(trace_len, trace_len).values()) if a.ext else ()
traced = torch.jit.trace(m, (ids, am) + xin)
del st
if fixed:
    shp = (1, S)
elif a.shape.startswith("enum:"):
    shp = ct.EnumeratedShapes(shapes=[(1, int(x)) for x in a.shape[5:].split(",")], default=(1, 512))
else:
    lo, hi = map(int, a.shape[6:].split("-")); shp = (1, ct.RangeDim(lower_bound=lo, upper_bound=hi, default=512))
print("converting", a.shape, "alpha", a.alpha, "rc", a.rc, "norm", a.norm, "smax", a.smax, flush=True)
def sdim(i):  # the flexible/fixed length dimension object
    return shp[1] if isinstance(shp, tuple) else None
if a.ext:
    if a.shape.startswith("enum:"):
        Ls = [int(x) for x in a.shape[5:].split(",")]
        mk = lambda f: ct.EnumeratedShapes(shapes=[f(L) for L in Ls], default=f(512))
        ins = [ct.TensorType(name="input_ids", shape=mk(lambda L: (1, L)), dtype=np.int32),
               ct.TensorType(name="attention_mask", shape=mk(lambda L: (1, L)), dtype=np.int32)]
        ins += [ct.TensorType(name=n, shape=mk(lambda L: (L, 256)), dtype=np.float16) for n in ("lcos", "lsin", "gcos", "gsin")]
        ins += [ct.TensorType(name="smask", shape=mk(lambda L: (1, 1, L, L)), dtype=np.float16)]
    else:
        lo, hi = map(int, a.shape[6:].split("-")); R = ct.RangeDim(lower_bound=lo, upper_bound=hi, default=512, symbol="S")
        ins = [ct.TensorType(name="input_ids", shape=(1, R), dtype=np.int32), ct.TensorType(name="attention_mask", shape=(1, R), dtype=np.int32)]
        ins += [ct.TensorType(name=n, shape=(R, 256), dtype=np.float16) for n in ("lcos", "lsin", "gcos", "gsin")]
        ins += [ct.TensorType(name="smask", shape=(1, 1, R, R), dtype=np.float16)]
else:
    ins = [ct.TensorType(name="input_ids", shape=shp, dtype=np.int32), ct.TensorType(name="attention_mask", shape=shp, dtype=np.int32)]
ml = ct.convert(traced, convert_to="mlprogram",
                inputs=ins,
                outputs=[ct.TensorType(name="embedding")],
                compute_precision=ct.precision.FLOAT32 if a.fp32 else ct.precision.FLOAT16,
                minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_NE)
if a.q8:
    from coremltools.optimize.coreml import OpLinearQuantizerConfig, OptimizationConfig, linear_quantize_weights
    ml = linear_quantize_weights(ml, config=OptimizationConfig(global_config=OpLinearQuantizerConfig(mode="linear_symmetric", weight_threshold=512)))
ml.save(a.out)
print("saved", a.out, "in %.1f s" % (time.time() - t0), flush=True)
