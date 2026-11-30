"""stdlib HTTP bench of llama-server /v1/embeddings (EG2 GGUF) on the same public sets as ane_bench.py
(one text per request unless bs>1). usage: lcpp_bench.py PORT OUTPREFIX"""
import sys, os, json, time, statistics, urllib.request, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TJ = json.load(open(os.path.join(ROOT, "results", "tokens.json")))
port, outp = sys.argv[1:3]
def post(inp):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/embeddings", json.dumps({"input": inp}).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))
res = {}
for s in ("fid", "long"):
    T = TJ[s]; V = []; N = []
    for x in T:
        r = post([x]); V.append(r["data"][0]["embedding"]); N.append(r["usage"]["prompt_tokens"])
    V = np.array(V, np.float32); np.save(f"{outp}.{s}.vec.npy", V)
    REF = np.load(os.path.join(ROOT, "results", f"ref-{s}.vec.npy")); nt = np.array([len(TJ["tokens"][x]) for x in T])
    c = (V / np.linalg.norm(V, axis=1, keepdims=True) * REF).sum(1)
    if s == "fid":
        d = c[:50]; lg = nt[:50] > 512
        res[s] = {"docs_min": float(d.min()), "docs_mean": float(d.mean()), "gt512_min": float(d[lg].min()), "q_min": float(c[50:].min()), "q_mean": float(c[50:].mean()), "ntok_match_ref": bool(N == nt.tolist()), "mrl": {}}
        for k in (512, 256, 128):
            a = V[:, :k] / np.linalg.norm(V[:, :k], axis=1, keepdims=True); r = REF[:, :k] / np.linalg.norm(REF[:, :k], axis=1, keepdims=True)
            ck = (a * r).sum(1); res[s]["mrl"][k] = {"docs_min": float(ck[:50].min()), "q_min": float(ck[50:].min())}
    else:
        res[s] = {"ntok": nt.tolist(), "cos": c.tolist(), "min": float(c.min()), "ntok_match_ref": bool(N == nt.tolist())}
    print(s, json.dumps(res[s]), flush=True)
docs = TJ["docs"]; post(docs[:8])
for name, sub, bs, reps in (("first64", docs[:64], 1, 2), ("all256", docs, 1, 1), ("first128_bs8", docs[:128], 8, 2), ("longtput", TJ["long"], 1, 1)):
    best = None
    for _ in range(reps):
        t0 = time.perf_counter(); toks = 0
        for i in range(0, len(sub), bs): toks += post(sub[i:i + bs])["usage"]["prompt_tokens"]
        dt = time.perf_counter() - t0
        rr = {"chunks": len(sub), "tokens": toks, "s": dt, "tok_per_s": toks / dt, "chunks_per_s": len(sub) / dt}
        if not best or rr["tok_per_s"] > best["tok_per_s"]: best = rr
    res[name] = best; print(f"{name}: {best['tok_per_s']:.0f} tok/s {best['chunks_per_s']:.1f} chunks/s ({best['tokens']} tok, {best['s']:.2f} s)", flush=True)
Q = TJ["queries"] * 2
for q in Q[:3]: post([q])
lat = []
for q in Q:
    t0 = time.perf_counter(); post([q]); lat.append((time.perf_counter() - t0) * 1000)
lat.sort(); res["query_ms"] = {"median": statistics.median(lat), "p90": lat[int(len(lat) * .9) - 1], "min": lat[0]}
print("query ms median %.2f p90 %.2f" % (res["query_ms"]["median"], res["query_ms"]["p90"]), flush=True)
json.dump(res, open(outp + ".json", "w"), indent=1)
