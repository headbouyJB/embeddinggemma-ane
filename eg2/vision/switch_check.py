"""Is there an ANE program-switch cost? Time a text-query predict (64 bucket) alone, then right after a vision stage
predict, sequentially in one thread (no concurrency). usage: switch_check.py STAGE.mlmodelc [N]"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
import eg2_mm as MM, coremltools as ct
NE = ct.ComputeUnit.CPU_AND_NE; N = int(sys.argv[2]) if len(sys.argv) > 2 else 30
st = ct.models.CompiledMLModel(sys.argv[1], compute_units=NE)
tq = ct.models.CompiledMLModel("pkg/c/eg2-64.mlmodelc", compute_units=NE)
e = np.full((1, 64, 512), 0.01, np.float16); am = np.ones((1, 64), np.int32)
buf = MM.new_vision_buffers(1); buf["mask"][:] = 1
first = "pixels" in [i.name for i in []] or "s0-" in sys.argv[1]
vin = {"pixels": buf["pixels"], "pos": buf["pos"], "cos": buf["cos"], "sin": buf["sin"], "mask": buf["mask"]} if first else \
      {"h": np.zeros((1, 2520, 768), np.float16), "cos": buf["cos"], "sin": buf["sin"], "mask": buf["mask"]}
for _ in range(3): tq.predict({"embeds": e, "attention_mask": am}); st.predict(vin)
def t(f):
    a = time.perf_counter(); f(); return (time.perf_counter() - a) * 1000
alone = [t(lambda: tq.predict({"embeds": e, "attention_mask": am})) for _ in range(N)]
after, vis = [], []
for _ in range(N):
    vis.append(t(lambda: st.predict(vin)))
    after.append(t(lambda: tq.predict({"embeds": e, "attention_mask": am})))
print(f"SWITCH {os.path.basename(sys.argv[1])}: text predict alone p50 {np.median(alone):.2f} ms; right after a vision stage "
      f"p50 {np.median(after):.2f} ms (max {max(after):.1f}); vision stage p50 {np.median(vis):.1f} ms")
