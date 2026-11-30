"""Vision model in a child process.

Why: coremltools' predict() holds the GIL for the whole call (measured: a pure-Python thread gets 2% of its normal
progress beside ANE vision predicts, 4.4% beside GPU ones, vision/gil_check.py). In one process, a 0.4 s vision predict
therefore stalls the text worker and every HTTP thread. In a child process the parent only waits on a pipe (GIL
released), so text queries keep flowing; lazy load = start the child, idle unload = stop it (all its memory returns).

Protocol over a multiprocessing Pipe (spawn context):
  parent -> child: (Hp, Wp, bytes of the resized uint8 image [Hp*16, Wp*16, 3]) | None (exit)
  child -> parent: ("ready", load_s) once | ("ok", n, bytes of float32 [n, 512]) | ("err", message)

The model may be one package or a comma-separated chain of stage packages (layers 0-4, 4-8, ...). Measured on the
M4 Pro (eg2/README.md): a text predict that meets an in-flight single 0.4 s vision package waits ~355 ms (p50); with
4-layer stages it waits ~45-50 ms (2-layer stages: the same), so serve the stage chain on the ANE. Between stages the
child also waits while `gate` (a multiprocessing Event the text worker sets while its HIGH lane has work) is set, up
to yield_max_s; that gate had no measurable effect on this Mac (vision/contend_check.py) and is kept as a cheap
priority hint.
"""
import os, sys, time
import numpy as np


def child_main(conn, model_path, pos_path, cu_name, gate=None, yield_max_s=2.0):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.modules.setdefault("transformers", None)
    import eg2_mm as MM
    try:
        t0 = time.perf_counter()
        import coremltools as ct
        cu = {"ane": ct.ComputeUnit.CPU_AND_NE, "gpu": ct.ComputeUnit.CPU_AND_GPU, "cpu": ct.ComputeUnit.CPU_ONLY}[cu_name]
        models = [ct.models.CompiledMLModel(p, compute_units=cu) for p in MM.vision_paths(model_path)]
        pos = np.load(pos_path, mmap_mode="r")
        buf = MM.new_vision_buffers(1)   # persistent input buffers (coremltools idle-free crash workaround)
        conn.send(("ready", time.perf_counter() - t0))

        def between():   # stage boundary: let pending text queries have the ANE first (bounded wait)
            if gate is not None and gate.is_set():
                t = time.perf_counter() + yield_max_s
                while gate.is_set() and time.perf_counter() < t:
                    time.sleep(0.001)
    except BaseException as e:  # noqa: BLE001
        conn.send(("err", f"vision load failed: {type(e).__name__}: {e}"))
        return
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg is None:
            return
        try:
            Hp, Wp, raw = msg
            a = np.frombuffer(raw, np.uint8).reshape(Hp * MM.PATCH, Wp * MM.PATCH, 3)
            p, _, _ = MM.patchify(a)
            n = MM.fill_vision(buf, 0, p, Hp, Wp, pos)
            soft = np.ascontiguousarray(MM.run_vision(models, buf, n, between), dtype=np.float32)
            conn.send(("ok", n, soft.tobytes()))
        except Exception as e:  # noqa: BLE001
            conn.send(("err", f"{type(e).__name__}: {e}"))


class VisionProcess:
    def __init__(self, model_path, pos_path, cu_name, gate=None, yield_max_s=2.0, load_timeout=600):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=child_main, args=(child, model_path, pos_path, cu_name, gate, yield_max_s), name="eg2-vision", daemon=True)
        self.proc.start()
        child.close()
        if not self.conn.poll(load_timeout):
            self.close(); raise TimeoutError(f"vision model did not load within {load_timeout} s")
        msg = self.conn.recv()
        if msg[0] != "ready":
            self.close(); raise RuntimeError(msg[1])
        self.load_s = msg[1]

    def predict(self, a_u8, Hp, Wp, timeout=120):
        self.conn.send((Hp, Wp, np.ascontiguousarray(a_u8, np.uint8).tobytes()))
        if not self.conn.poll(timeout):
            raise TimeoutError(f"vision predict took more than {timeout} s")
        msg = self.conn.recv()
        if msg[0] != "ok":
            raise RuntimeError(msg[1])
        return np.frombuffer(msg[2], np.float32).reshape(msg[1], 512)

    def close(self, wait=10):
        try:
            self.conn.send(None)
        except (OSError, ValueError):
            pass
        self.proc.join(wait)
        if self.proc.is_alive():   # our own child only
            self.proc.terminate(); self.proc.join(5)
        self.conn.close()
