"""Minimal repro: the native MIL `gelu` op on the Apple Neural Engine vs the same function written out.

fp16 mlprograms built with the MIL builder (no torch):
  native   : mb.gelu(x, mode=MODE)  (what the torch frontend emits for F.gelu; checked on the TorchScript path)
  explicit : 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))  (the same function as elementary ops)
A one-op program is placed on the CPU, so the ANE variants wrap the activation in two identity linears
(exact in fp16; checked below) to get the whole graph onto the ANE. MLComputePlan prints the placement.
CPU rows use the bare one-op programs. Errors are against a float64 reference on evenly spaced fp16 inputs
(tanh-GELU for TANH_APPROXIMATION, erf-GELU for EXACT). The explicit variant is always the tanh formula, so under
--mode EXACT it also carries the tanh approximation's own error and is not a like-for-like replacement.

usage: python repro/gelu_ane_repro.py [--mode TANH_APPROXIMATION|EXACT]
"""
import argparse, math, os, platform, subprocess, tempfile
from collections import Counter
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.models.compute_plan import MLComputePlan

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="TANH_APPROXIMATION", choices=["TANH_APPROXIMATION", "EXACT"])
a = ap.parse_args()

SHAPE = (1, 512, 1024)  # 524,288 inputs
x = np.linspace(-8.0, 8.0, int(np.prod(SHAPE))).astype(np.float16).reshape(SHAPE)
x64 = x.astype(np.float64)
if a.mode == "EXACT":
    ref = 0.5 * x64 * (1.0 + np.vectorize(math.erf)(x64 / math.sqrt(2.0)))
else:
    ref = 0.5 * x64 * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x64 + 0.044715 * x64 ** 3)))
EYE = np.eye(SHAPE[-1], dtype=np.float16)
C0, C1 = np.float16(math.sqrt(2.0 / math.pi)), np.float16(0.044715)


def gelu_native(h):
    return mb.gelu(x=h, mode=a.mode)


def gelu_explicit(h):
    inner = mb.mul(x=mb.add(x=h, y=mb.mul(x=mb.mul(x=mb.mul(x=h, y=h), y=h), y=C1)), y=C0)
    return mb.mul(x=mb.mul(x=h, y=np.float16(0.5)), y=mb.add(x=mb.tanh(x=inner), y=np.float16(1.0)))


def program(f, wrapped):
    @mb.program(input_specs=[mb.TensorSpec(shape=SHAPE, dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        if not wrapped:
            return mb.identity(x=f(x), name="y")
        return mb.linear(x=f(mb.linear(x=x, weight=EYE)), weight=EYE, name="y")
    return prog


def run(prog, cu, td, tag):
    cu = getattr(ct.ComputeUnit, cu)
    m = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                   minimum_deployment_target=ct.target.macOS15, compute_units=cu)
    p = os.path.join(td, tag + ".mlpackage"); m.save(p)
    m = ct.models.MLModel(p, compute_units=cu)
    y = m.predict({"x": x})["y"].astype(np.float64)
    plan = MLComputePlan.load_from_path(path=m.get_compiled_model_path(), compute_units=cu)
    where = Counter()
    for fn in plan.model_structure.program.functions.values():
        for op in fn.block.operations:
            u = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if u is not None and op.operator_name not in ("const", "ios18.identity", "identity"):
                dev = type(u.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "")
                where[f"{op.operator_name.split('.')[-1]}@{dev}"] += 1
    return y, ", ".join(f"{k} x{v}" if v > 1 else k for k, v in sorted(where.items()))


BINS = [(-8, -3), (-3, -0.5), (-0.5, 0.5), (0.5, 3), (3, 8.001)]
xs = x64.ravel()


def row(name, y):
    e = np.abs(y.ravel() - ref.ravel())
    cells = []
    for lo, hi in BINS:
        s = (xs >= lo) & (xs < hi)
        cells.append(f"{e[s].max():.2e} / {e[s].mean():.1e}")
    return f"| {name} | {e.max():.2e} | {e.mean():.2e} | " + " | ".join(cells) + f" | {xs[e.argmax()]:.3f} |"


chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
build = subprocess.run(["sw_vers", "-buildVersion"], capture_output=True, text=True).stdout.strip()
print(f"macOS {platform.mac_ver()[0]} ({build}), {chip}, coremltools {ct.__version__}, numpy {np.__version__}")
print(f"gelu mode {a.mode}; {x.size:,} fp16 inputs evenly spaced in [-8, 8]; reference float64\n")
floor = np.abs(ref.astype(np.float16).astype(np.float64) - ref)
with tempfile.TemporaryDirectory() as td:
    ident, where_id = run(program(lambda h: h, True), "CPU_AND_NE", td, "ident")
    print(f"sanity: identity linears alone on CPU_AND_NE [{where_id}]: max |y - x| = {np.abs(ident - x64).max():.1e}\n")
    hdr = "| variant | max abs err | mean abs err | " + " | ".join(f"x in [{lo},{hi:g}) max / mean" for lo, hi in BINS) + " | x at max |"
    print(hdr); print("|" + "---|" * (hdr.count("|") - 1))
    print(row("fp16 rounding of the reference (floor)", ref.astype(np.float16).astype(np.float64)))
    places = []
    for name, f in (("native gelu", gelu_native), ("explicit formula", gelu_explicit)):
        for cu, wrapped in (("CPU_ONLY", False), ("CPU_AND_NE", True)):
            y, where = run(program(f, wrapped), cu, td, f"{name}-{cu}".replace(" ", "_"))
            print(row(f"{name}, {cu}", y), flush=True); places.append(f"{name}, {cu}: {where}")
    print("\nplacement (MLComputePlan):"); [print("  " + p) for p in places]
