"""load all functions of a compiled multifunction .mlmodelc (CompiledMLModel) in one process; print total load s + RSS.
usage: load_mf.py MLMODELC CU S1,S2,..."""
import sys, time, resource, numpy as np, coremltools as ct
p, cu, Ss = sys.argv[1], getattr(ct.ComputeUnit, sys.argv[2]), [int(x) for x in sys.argv[3].split(",")]
t0 = time.perf_counter(); ms = {S: ct.models.CompiledMLModel(p, compute_units=cu, function_name=f"s{S}") for S in Ss}; ld = time.perf_counter() - t0
keep = []
for S, m in ms.items():
    d = {"input_ids": np.full((1, S), 100, np.int32), "attention_mask": np.ones((1, S), np.int32)}; keep.append(d); m.predict(d)
print(f"MFLOAD {len(Ss)} functions load {ld:.2f} s, + first predicts {time.perf_counter()-t0:.2f} s, ru_maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.2f} GB")
