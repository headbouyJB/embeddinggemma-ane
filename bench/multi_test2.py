"""Stress: alternate predicts across several loaded bucket packages (crash hunt; see docs/embeddinggemma-300m.md "Known issues").
usage: N=400 multi_test2.py PKG:S [PKG:S...]"""
import sys, os, numpy as np, faulthandler; faulthandler.enable()
if os.environ.get("TORCH"): import torch
import coremltools as ct
ms = {}
for a in sys.argv[1:]:
    p, b = a.split(":"); ms[int(b)] = ct.models.MLModel(p, compute_units=ct.ComputeUnit.CPU_AND_NE)
rng = np.random.default_rng(0)
for it in range(int(os.environ.get("N", 60))):
    b = list(ms)[it % len(ms)]; n = int(rng.integers(5, b))
    x = np.zeros((1, b), np.int32); x[0, :n] = rng.integers(10, int(os.environ.get("VMAX", 5000)), n); am = np.zeros((1, b), np.int32); am[0, :n] = 1
    v = ms[b].predict({"input_ids": x, "attention_mask": am})["embedding"][0]
    print(it, b, n, v[:2], flush=True)
