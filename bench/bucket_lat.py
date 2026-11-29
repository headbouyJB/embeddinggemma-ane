"""per-bucket latency (median of 15 predicts, full real-length-ish input) for single packages.
usage: bucket_lat.py CU PKG:S [PKG:S...]  (one model loaded at a time; writes results/bucket_lat_CU.json)"""
import sys, time, statistics, json, numpy as np, coremltools as ct
cu = getattr(ct.ComputeUnit, sys.argv[1]); out = {}
for sp in sys.argv[2:]:
    p, S = sp.rsplit(":", 1); S = int(S)
    fn = None
    if "@" in p: p, fn = p.split("@")
    t0 = time.perf_counter(); m = ct.models.MLModel(p, compute_units=cu, function_name=fn) if fn else ct.models.MLModel(p, compute_units=cu); ld = time.perf_counter() - t0
    x = np.random.default_rng(0).integers(10, 200000, (1, S)).astype(np.int32); am = np.ones((1, S), np.int32)
    d = {"input_ids": x, "attention_mask": am}
    for _ in range(3): m.predict(d)
    ts = []
    for _ in range(15):
        t = time.perf_counter(); m.predict(d); ts.append((time.perf_counter() - t) * 1000)
    med = statistics.median(ts); out[S] = {"ms": med, "load_s": ld, "tok_per_s_full": S / med * 1000}
    print(f"S={S} load {ld:.1f} s  median {med:.2f} ms  -> {S/med*1000:.0f} tok/s at full bucket", flush=True)
    del m
import os; os.makedirs("results", exist_ok=True)
json.dump(out, open(os.path.join("results", f"bucket_lat_{sys.argv[1]}.json"), "w"), indent=1)
