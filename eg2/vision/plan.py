"""Compute plan of a compiled package: op count and estimated cost share per device, non-ANE ops by type.
usage: plan.py CU PKG.mlmodelc [PKG ...]"""
import sys
from collections import Counter
import coremltools as ct
from coremltools.models.compute_plan import MLComputePlan
CU = getattr(ct.ComputeUnit, sys.argv[1])
for path in sys.argv[2:]:
    plan = MLComputePlan.load_from_path(path=path, compute_units=CU)
    cnt, cost, other = Counter(), Counter(), Counter()
    for fname, f in plan.model_structure.program.functions.items():
        for op in f.block.operations:
            u = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if u is None: continue
            dev = type(u.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "")
            cnt[dev] += 1
            c = plan.get_estimated_cost_for_mlprogram_operation(op)
            if c is not None: cost[dev] += c.weight
            if dev != "NeuralEngine": other[op.operator_name] += 1
    print(f"PLAN {path} {sys.argv[1]}: ops {dict(cnt)} est-cost share { {k: round(v, 4) for k, v in cost.items()} } non-ANE {dict(other)}", flush=True)
