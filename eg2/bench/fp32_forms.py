"""fp32 torch check of the attention forms (eg2_ane.ATTN): each form vs the sentence-transformers fp32 reference on the
60 fid texts (unpadded, S = ntok), and the max |difference| between forms. usage: fp32_forms.py OUT.json"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eg2_ane as E
R = os.path.join(E.ROOT, "results"); TJ = json.load(open(os.path.join(R, "tokens.json")))
REF = np.load(os.path.join(R, "ref-fid.vec.npy")); W = E.load_weights()
out = {}; vecs = {}
for form in E.ATTN_FORMS:
    E.ATTN = form; vs = []
    for x in TJ["fid"]:
        ids = TJ["tokens"][x]
        with torch.no_grad():
            vs.append(E.EG2(W, len(ids), "ids").eval()(torch.tensor([ids]), torch.ones(1, len(ids), dtype=torch.int32))[0].double().numpy())
    vs = np.array(vs); vecs[form] = vs; c = (vs * REF).sum(1)
    out[form] = {"docs_min": float(c[:50].min()), "q_min": float(c[50:].min()), "all_min": float(c.min())}
    print(form, out[form], flush=True)
for f in [x for x in E.ATTN_FORMS if x != "repeat"]:
    d = float(np.abs(vecs[f] - vecs["repeat"]).max()); bit = bool((vecs[f] == vecs["repeat"]).all())
    out[f]["max_abs_vs_repeat"] = d; out[f]["bit_identical_to_repeat"] = bit
    print(f, "vs repeat: max |diff|", d, "bit-identical", bit, flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
