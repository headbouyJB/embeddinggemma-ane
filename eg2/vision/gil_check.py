"""Does coremltools' predict() hold the GIL? A pure-Python counter thread runs alone, then beside back-to-back vision predicts.
usage: gil_check.py CU"""
import sys, os, time, threading, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
import eg2_mm as MM, coremltools as ct
m = ct.models.CompiledMLModel("pkg/v/eg2-vision-2520.mlmodelc", compute_units=getattr(ct.ComputeUnit, sys.argv[1]))
buf = MM.new_vision_buffers(1); buf["mask"][:] = 1; m.predict(buf)
def count(secs):
    n, t = 0, time.perf_counter() + secs
    while time.perf_counter() < t: n += 1
    return n
alone = count(3)
stop = threading.Event(); k = [0]
def loop():
    while not stop.is_set(): m.predict(buf); k[0] += 1
th = threading.Thread(target=loop); th.start(); time.sleep(0.3)
busy = count(3); stop.set(); th.join()
print(f"GIL {sys.argv[1]}: counter alone {alone:,} / beside predicts {busy:,} = {busy / alone:.1%} ({k[0]} predicts)")
