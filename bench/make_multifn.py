"""merge fixed-bucket packages into one multifunction mlpackage (weights deduplicated).
usage: make_multifn.py OUT.mlpackage PKG:S [PKG:S...] -> functions s<S>"""
import sys, time, coremltools as ct
t0 = time.time(); desc = ct.utils.MultiFunctionDescriptor()
for sp in sys.argv[2:]:
    p, S = sp.rsplit(":", 1); desc.add_function(p, src_function_name="main", target_function_name=f"s{S}")
desc.default_function_name = "s" + sys.argv[-1].rsplit(":", 1)[1]
ct.utils.save_multifunction(desc, sys.argv[1]); print("saved", sys.argv[1], "%.1f s" % (time.time() - t0))
