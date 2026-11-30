"""Convert the EG2 vision tower + pooler + embed_vision to a fixed-shape Core ML mlprogram (fp16, CPU_AND_NE).
usage: convert_vision.py OUT.mlpackage [--B 1] [--N 2520] [--alpha A] [--gelu tanh|op] [--pool eps|scale]
       [--fp32] [--nlayers N] [--refcase img__shapes.png]
Inputs (pool-group order, see eg2_vision.py): pixels fp16 [B,N,768] (0..1), pos fp16 [B,N,768], cos/sin fp16 [B,N,64],
mask int32 [B,N]. Output "soft" [B,N/9,512] (soft tokens in text-embedding space, before any sqrt(512) handling)."""
import argparse, sys, os, time, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eg2_vision as V
E = V.E
import coremltools as ct

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--B", type=int, default=1); ap.add_argument("--N", type=int, default=V.NMAX)
ap.add_argument("--alpha", type=float, default=1.0); ap.add_argument("--gelu", default="tanh"); ap.add_argument("--pool", default="eps")
ap.add_argument("--fp32", action="store_true"); ap.add_argument("--nlayers", type=int, default=16)
ap.add_argument("--refcase", default="img__shapes.png"); ap.add_argument("--stage", default=None, help="lo:hi = layers [lo,hi) only (VisionStage)")
a = ap.parse_args()

# coremltools 9.0 _cast fix (same workaround as bench/convert.py; modified copy of coremltools' _cast, (c) Apple, BSD-3)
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
E.GELU = a.gelu; V.VNLAYERS = a.nlayers
W = V.load_weights()
m = V.fold(V.VisionANE(W, a.N, a.B).eval(), a.alpha, a.pool)
json.dump({"args": vars(a)}, open(a.out + ".args.json", "w"))
lo, hi = (int(x) for x in a.stage.split(":")) if a.stage else (0, 16)
full = m
if a.stage:
    m = V.VisionStage(full, lo, hi).eval()
# exactness self-check of the folded fp32 graph vs the ST reference soft tokens (full depth only)
ref = os.path.join(V.ROOT, "results", "vision-ref", a.refcase + ".npz")
R = np.load(ref) if os.path.exists(ref) else {}
if a.nlayers == 16 and not a.stage and "pixel_values" in R:   # (vision/ref_mm.py writes them; stripped after the study)
    pv, pid = R["pixel_values"][0], R["image_position_ids"][0]
    valid = (pid != -1).all(-1); n = int(valid.sum()); Hp = int(pid[valid][:, 1].max()) + 1; Wp = int(pid[valid][:, 0].max()) + 1
    d, ns = V.vision_inputs(W, pv[:n], pid[:n], Hp, Wp, a.N)
    xs = [torch.from_numpy(np.repeat(d[k], a.B, 0)) for k in ("pixels", "pos", "cos", "sin", "mask")]
    with torch.no_grad(): o = m(*xs)[0, :ns].numpy()
    S = R["soft"].reshape(-1, 512)
    c = (o * S).sum(1) / np.linalg.norm(o, axis=1) / np.linalg.norm(S, axis=1)
    print(f"folded rewrite vs ST soft tokens: min token cos {c.min():.7f}, max|diff| {np.abs(o - S).max():.2e}", flush=True)
B, N = a.B, a.N
rope = (torch.rand(B, N, 64), torch.rand(B, N, 64), torch.ones(B, N, dtype=torch.int32))
ex = ((torch.rand(B, N, 768), torch.randn(B, N, 768) * 0.1) if lo == 0 else (torch.randn(B, N, 768) * 100,)) + rope
traced = torch.jit.trace(m, ex)
del W
f16 = np.float16
ins = ([ct.TensorType(name="pixels", shape=(B, N, 768), dtype=f16), ct.TensorType(name="pos", shape=(B, N, 768), dtype=f16)] if lo == 0
       else [ct.TensorType(name="h", shape=(B, N, 768), dtype=f16)]) + [
       ct.TensorType(name="cos", shape=(B, N, 64), dtype=f16), ct.TensorType(name="sin", shape=(B, N, 64), dtype=f16),
       ct.TensorType(name="mask", shape=(B, N), dtype=np.int32)]
ml = ct.convert(traced, convert_to="mlprogram", inputs=ins, outputs=[ct.TensorType(name="soft" if hi == 16 else "h_out")],
                compute_precision=ct.precision.FLOAT32 if a.fp32 else ct.precision.FLOAT16,
                minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_NE)
ml.save(a.out)
print("saved", a.out, "in %.1f s" % (time.time() - t0), flush=True)
