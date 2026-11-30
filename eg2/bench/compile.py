"""compile an .mlpackage to a persistent .mlmodelc (the ANE compile cache applies to these). usage: compile.py IN.mlpackage OUT.mlmodelc"""
import sys, shutil, coremltools as ct
p = ct.utils.compile_model(sys.argv[1]); shutil.rmtree(sys.argv[2], ignore_errors=True); shutil.move(str(p), sys.argv[2]); print("compiled", sys.argv[2])
