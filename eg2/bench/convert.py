"""Convert the EG2 text path to a fixed-length Core ML mlprogram (fp16 compute, CPU_AND_NE).
usage: convert.py OUT.mlpackage S [--emb embeds|ids] [--alpha A] [--beta auto:T|F] [--gamma auto:T|F]
       [--ps auto:T|none] [--gelu tanh|op] [--outs O] [--fp32] [--q8] [--nlayers N] [--attn mqa-fold|repeat]
Inputs: emb=embeds -> "embeds" fp16 [1,S,512] (raw embed_tokens rows; client gathers) + "attention_mask" int32 [1,S]
        emb=ids    -> "input_ids" int32 [1,S] + "attention_mask".   Output "embedding" [1,768] (L2-normalised).
Scales are calibrated on eg2_ane.calib_texts() (disjoint from the fid and long sets) and written to OUT.scales.json.
--attn: the attention form (eg2_ane.ATTN). The default mqa-fold is the only one the server loads; "repeat" is the
transformers form that is wrong on the ANE at S = 2048 (eg2/README.md, Known issues), kept for the repro.
The package's user_defined_metadata records eg2.attn, eg2.converter (eg2_ane.CONVERTER_VERSION) and eg2.seq; the server
reads them from the compiled bundle and refuses a bucket without the mqa-fold marker."""
import argparse, sys, os, time, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eg2_ane as E
import coremltools as ct

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("S", type=int)
ap.add_argument("--emb", default="embeds"); ap.add_argument("--alpha", type=float, default=1.0)
ap.add_argument("--beta", default="1"); ap.add_argument("--gamma", default="1"); ap.add_argument("--ps", default="none")
ap.add_argument("--gelu", default="tanh"); ap.add_argument("--outs", type=float, default=1.0)
ap.add_argument("--fp32", action="store_true"); ap.add_argument("--q8", action="store_true"); ap.add_argument("--nlayers", type=int, default=24)
ap.add_argument("--attn", default=E.ATTN, choices=E.ATTN_FORMS)
a = ap.parse_args()

# coremltools 9.0 _cast fails on numpy-2 one-element arrays (same workaround as ../bench/convert.py, the EG-300M build;
# modified copy of coremltools.converters.mil.frontend.torch.ops._cast, (c) Apple Inc., BSD-3-Clause)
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
E.GELU = a.gelu; E.OUTS = a.outs; E.NLAYERS = a.nlayers; E.ATTN = a.attn
W = E.load_weights(); tk = E.tokenizer(); cal = E.calib_texts()
beta = E.calib(W, cal, tk, "gu", float(a.beta[5:])) if a.beta.startswith("auto:") else float(a.beta)
gamma = E.calib(W, cal, tk, "pgu", float(a.gamma[5:])) if a.gamma.startswith("auto:") else float(a.gamma)
if a.ps.startswith("auto:"):
    E.PS.update(E.calib_ps(lambda S: E.fold_scales(E.EG2(W, S).eval(), a.alpha, beta, gamma), cal, tk, float(a.ps[5:])))
print("beta", beta, "gamma", gamma, "ps sites", len(E.PS), "attn", a.attn, flush=True)
json.dump({"args": vars(a), "beta": beta, "gamma": gamma, "ps": E.PS}, open(a.out + ".scales.json", "w"), indent=0)
S = a.S
m = E.fold_scales(E.EG2(W, S, a.emb).eval(), a.alpha, beta, gamma)
# exactness check of the folded fp32 rewrite vs the ST fp32 reference (padded to the bucket)
R = os.path.join(E.ROOT, "results"); TJ = json.load(open(os.path.join(R, "tokens.json")))
REF = np.load(os.path.join(R, "ref-fid.vec.npy")); EMB = W["embed_tokens.weight"].half().float()
for i in (50, 14):
    ids = TJ["tokens"][TJ["fid"][i]][:S]; n = len(ids)
    if len(TJ["tokens"][TJ["fid"][i]]) > S: continue
    xi = torch.zeros(1, S, dtype=torch.long); xi[0, :n] = torch.tensor(ids); am = torch.zeros(1, S, dtype=torch.int32); am[0, :n] = 1
    with torch.no_grad(): v = m(EMB[xi] if a.emb == "embeds" else xi.int(), am)[0].numpy()
    print(f"rewrite vs ST cos = {float(v @ REF[i]):.7f} (fid {i}, ntok {n})", flush=True)
if a.emb == "embeds":
    ex = (torch.randn(1, S, 512) * 0.03, torch.ones(1, S, dtype=torch.int32))
    ins = [ct.TensorType(name="embeds", shape=(1, S, 512), dtype=np.float16), ct.TensorType(name="attention_mask", shape=(1, S), dtype=np.int32)]
else:
    ex = (torch.randint(10, 1000, (1, S), dtype=torch.int32), torch.ones(1, S, dtype=torch.int32))
    ins = [ct.TensorType(name="input_ids", shape=(1, S), dtype=np.int32), ct.TensorType(name="attention_mask", shape=(1, S), dtype=np.int32)]
traced = torch.jit.trace(m, ex)
del W
ml = ct.convert(traced, convert_to="mlprogram", inputs=ins, outputs=[ct.TensorType(name="embedding")],
                compute_precision=ct.precision.FLOAT32 if a.fp32 else ct.precision.FLOAT16,
                minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_NE)
if a.q8:
    from coremltools.optimize.coreml import OpLinearQuantizerConfig, OptimizationConfig, linear_quantize_weights
    ml = linear_quantize_weights(ml, config=OptimizationConfig(global_config=OpLinearQuantizerConfig(mode="linear_symmetric", weight_threshold=512)))
ml.user_defined_metadata.update({"eg2.attn": a.attn, "eg2.converter": str(E.CONVERTER_VERSION), "eg2.seq": str(S)})
ml.save(a.out)
print("saved", a.out, "in %.1f s" % (time.time() - t0), flush=True)
