"""Apple Neural Engine: wrong attention probabilities for heads 1..3 of a multi-query attention block at some sequence lengths
(on an M4 Pro: 2047, 2048, 2049, 3072, 4096 wrong; 1024, 1792, 1984, 2016 correct).

Standalone; needs only numpy, torch and coremltools (random seeded weights, no model files).

    python ane_mqa_softmax_repro.py [S] [CU] [variant]
        S        sequence length (default 2048)
        CU       CPU_AND_NE (default) | CPU_ONLY | CPU_AND_GPU
        variant  repeat (default: k repeat_interleave'd to 4 heads) | mqa (workaround: query heads folded into the sequence axis)

Graph (fp16 mlprogram, macOS15 target):
    h [1,S,512]  ->  q = Linear(512 -> 4*512) -> [1,4,S,512] -> RMSNorm * w_q
                     k = Linear(512 -> 512)   -> [1,1,S,512] -> RMSNorm * w_k -> repeat_interleave(4, dim=1)
    probs = softmax(q @ k^T + pad_mask, -1)  [1,4,S,S],  pad_mask = (1 - attention_mask[1,S]) * -10000
Prints, per head, the minimum over valid query rows of the cosine between the device output and torch fp32,
and where MLComputePlan places each op.
"""
import os, shutil, sys, tempfile, numpy as np, torch
import coremltools as ct
from collections import Counter
from coremltools.models.compute_plan import MLComputePlan

S = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
CU = sys.argv[2] if len(sys.argv) > 2 else "CPU_AND_NE"
VAR = sys.argv[3] if len(sys.argv) > 3 else "repeat"
D, NH, HD, N_VALID = 512, 4, 512, 469
g = torch.Generator().manual_seed(0)


def rms(x, w):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * w


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q = torch.nn.Linear(D, NH * HD, bias=False); self.k = torch.nn.Linear(D, HD, bias=False)
        self.q.weight.data = torch.randn(NH * HD, D, generator=g) * 0.03; self.k.weight.data = torch.randn(HD, D, generator=g) * 0.03
        self.wq = torch.rand(HD, generator=g) + 0.5; self.wk = torch.rand(HD, generator=g) * 0.1 + 0.02

    def forward(self, h, am):
        pad = (1.0 - am.float())[:, None, None, :] * -10000.0
        q = rms(self.q(h).view(1, S, NH, HD).transpose(1, 2), self.wq)
        k = rms(self.k(h).view(1, S, 1, HD).transpose(1, 2), self.wk)
        if VAR == "mqa":   # exact rewrite: [1,1,4S,512] @ [1,1,512,S]
            return torch.softmax(torch.matmul(q.reshape(1, 1, NH * S, HD), k.transpose(-1, -2)) + pad, -1).reshape(1, NH, S, S)
        k = k.repeat_interleave(NH, 1)
        return torch.softmax(torch.matmul(q, k.transpose(-1, -2)) + pad, -1)


blk = Block().eval()
tmp = tempfile.mkdtemp(prefix="ane-repro-")
try:
    ml = ct.convert(torch.jit.trace(blk, (torch.randn(1, S, D), torch.ones(1, S, dtype=torch.int32))), convert_to="mlprogram",
                    inputs=[ct.TensorType(name="h", shape=(1, S, D), dtype=np.float16), ct.TensorType(name="am", shape=(1, S), dtype=np.int32)],
                    outputs=[ct.TensorType(name="probs")], compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.macOS15)
    p = os.path.join(tmp, "block.mlpackage"); ml.save(p)
    if os.environ.get("SAVE_TO"):
        shutil.copytree(p, os.environ["SAVE_TO"], dirs_exist_ok=True)
    c = ct.utils.compile_model(p, os.path.join(tmp, "block.mlmodelc"))
    m = ct.models.CompiledMLModel(str(c), compute_units=getattr(ct.ComputeUnit, CU))
    plan = MLComputePlan.load_from_path(path=str(c), compute_units=getattr(ct.ComputeUnit, CU))
    where = Counter()
    for fn in plan.model_structure.program.functions.values():
        for op in fn.block.operations:
            u = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if u is not None and op.operator_name != "const":
                where[f"{op.operator_name.split('.')[-1]}@{type(u.preferred_compute_device).__name__[2:-13]}"] += 1
    rs = np.random.default_rng(1)
    h = (rs.standard_normal((1, S, D)) * 2.0).astype(np.float16); am = np.zeros((1, S), np.int32); am[0, :N_VALID] = 1
    o = m.predict({"h": h, "am": am})["probs"].astype(np.float64)[0, :, :N_VALID, :N_VALID]
    with torch.no_grad():
        r = blk(torch.from_numpy(h.astype(np.float32)), torch.from_numpy(am)).double().numpy()[0, :, :N_VALID, :N_VALID]
    cos = (o * r).sum(-1) / (np.linalg.norm(o, axis=-1) * np.linalg.norm(r, axis=-1))
    print(f"S={S} {CU} {VAR}: per-head min row cosine vs fp32 {[round(float(c), 6) for c in cos.min(-1)]}", flush=True)
    print("placement:", ", ".join(f"{k} x{v}" if v > 1 else k for k, v in sorted(where.items())))
finally:
    shutil.rmtree(tmp, ignore_errors=True)
