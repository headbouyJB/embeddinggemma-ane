"""load per-bucket compiled .mlmodelc files in one process; total load s, RSS, and system free-memory delta.
usage: load_sep.py CU DIR S1,S2,...  (expects DIR/eg-S.mlmodelc)"""
import sys, time, resource, subprocess, numpy as np, coremltools as ct
def free_gb():
    o = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    pg = 16384; v = {l.split(":")[0]: int(l.split(":")[1].strip(" .")) for l in o.splitlines()[1:] if ":" in l}
    return (v["Pages free"] + v.get("Pages speculative", 0)) * pg / 1e9
cu, D, Ss = getattr(ct.ComputeUnit, sys.argv[1]), sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
f0 = free_gb(); t0 = time.perf_counter(); ms = {}; per = []
for S in Ss:
    t = time.perf_counter(); ms[S] = ct.models.CompiledMLModel(f"{D}/eg-{S}.mlmodelc", compute_units=cu); per.append(round(time.perf_counter() - t, 2))
ld = time.perf_counter() - t0; keep = []
for S, m in ms.items():
    d = {"input_ids": np.full((1, S), 100, np.int32), "attention_mask": np.ones((1, S), np.int32)}; keep.append(d); m.predict(d)
print(f"SEPLOAD {len(Ss)} models load {ld:.2f} s per {per}; ru_maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.2f} GB; free-pages drop {f0-free_gb():.2f} GB")
