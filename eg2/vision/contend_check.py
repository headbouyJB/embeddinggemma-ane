"""Text-predict latency on the ANE while ANOTHER PROCESS loops vision stage predicts (2 processes, no HTTP).
usage: contend_check.py STAGE.mlmodelc gate|nogate [secs]"""
import sys, os, time, numpy as np, multiprocessing as mp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))

def child(path, gate, stop, use_gate, n):
    import coremltools as ct, eg2_mm as MM
    st = ct.models.CompiledMLModel(path, compute_units=ct.ComputeUnit.CPU_AND_NE)
    buf = MM.new_vision_buffers(1); buf["mask"][:] = 1
    vin = {"h": np.zeros((1, 2520, 768), np.float16), "cos": buf["cos"], "sin": buf["sin"], "mask": buf["mask"]}
    st.predict(vin); n.value = -1
    while not stop.is_set():
        if use_gate:
            while gate.is_set() and not stop.is_set(): time.sleep(0.001)
        st.predict(vin); n.value += 1

if __name__ == "__main__":
    import coremltools as ct
    ctx = mp.get_context("spawn"); gate, stop = ctx.Event(), ctx.Event(); n = ctx.Value("i", 0)
    p = ctx.Process(target=child, args=(sys.argv[1], gate, stop, sys.argv[2] == "gate", n)); p.start()
    tq = ct.models.CompiledMLModel("pkg/c/eg2-64.mlmodelc", compute_units=ct.ComputeUnit.CPU_AND_NE)
    e = np.full((1, 64, 512), 0.01, np.float16); am = np.ones((1, 64), np.int32); tq.predict({"embeds": e, "attention_mask": am})
    while n.value != -1: time.sleep(0.05)
    lat = []; t_end = time.time() + float(sys.argv[3] if len(sys.argv) > 3 else 20)
    while time.time() < t_end:
        time.sleep(0.05)
        a = time.perf_counter(); gate.set(); tq.predict({"embeds": e, "attention_mask": am}); gate.clear(); lat.append((time.perf_counter() - a) * 1000)
    stop.set(); p.join(30)
    print(f"CONTEND {os.path.basename(sys.argv[1])} {sys.argv[2]}: text predict p50 {np.percentile(lat, 50):.1f} p90 {np.percentile(lat, 90):.1f} "
          f"max {max(lat):.1f} ms (n {len(lat)}); vision stages done {n.value}")
