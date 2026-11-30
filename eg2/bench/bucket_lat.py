"""per-bucket latency (median of N predicts at a full-length input) for single EG2 packages, one loaded at a time.
usage: bucket_lat.py CU OUT.json PKG:S [PKG:S...]   (records load time, ru_maxrss after each)"""
import sys, time, statistics, json, resource, numpy as np, coremltools as ct
cu = getattr(ct.ComputeUnit, sys.argv[1]); out = {}
for sp in sys.argv[3:]:
    p, S = sp.rsplit(":", 1); S = int(S)
    t0 = time.perf_counter()
    m = ct.models.CompiledMLModel(p, compute_units=cu) if p.rstrip("/").endswith(".mlmodelc") else ct.models.MLModel(p, compute_units=cu)
    ld = time.perf_counter() - t0
    x = (np.random.default_rng(0).standard_normal((1, S, 512)) * 0.03).astype(np.float16); am = np.ones((1, S), np.int32)
    d = {"embeds": x, "attention_mask": am}
    for _ in range(3): m.predict(d)
    n = 15 if S <= 2048 else 7
    ts = []
    for _ in range(n):
        t = time.perf_counter(); m.predict(d); ts.append((time.perf_counter() - t) * 1000)
    med = statistics.median(ts)
    out[S] = {"ms": med, "load_s": ld, "tok_per_s_full": S / med * 1000, "maxrss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9}
    print(f"S={S} load {ld:.1f} s  median {med:.2f} ms  -> {S/med*1000:.0f} tok/s at full bucket  maxrss {out[S]['maxrss_gb']:.2f} GB", flush=True)
    del m
json.dump(out, open(sys.argv[2], "w"), indent=1)
