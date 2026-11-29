"""load-time test: compile .mlpackage -> .mlmodelc once (coremltools.utils.compile_model), then load the
compiled model with CompiledMLModel in fresh processes. usage: load_test.py compile PKG OUT.mlmodelc | load MLMODELC S CU"""
import sys, time, numpy as np, coremltools as ct
if sys.argv[1] == "compile":
    t0 = time.perf_counter(); p = ct.utils.compile_model(sys.argv[2], sys.argv[3]); print("compiled", p, "%.1f s" % (time.perf_counter() - t0))
else:
    S = int(sys.argv[3]); cu = getattr(ct.ComputeUnit, sys.argv[4])
    fn = sys.argv[5] if len(sys.argv) > 5 else None
    t0 = time.perf_counter()
    m = ct.models.CompiledMLModel(sys.argv[2], compute_units=cu, function_name=fn) if fn else ct.models.CompiledMLModel(sys.argv[2], compute_units=cu)
    ld = time.perf_counter() - t0
    d = {"input_ids": np.ones((1, S), np.int32) * 100, "attention_mask": np.ones((1, S), np.int32)}
    t0 = time.perf_counter(); m.predict(d); first = time.perf_counter() - t0
    print(f"LOAD {sys.argv[2]} {fn or ''} load {ld:.2f} s first predict {first*1000:.0f} ms")
