"""Benchmark server/ane_server.py over HTTP with the same text as bench/ane_bench.py.
usage: http_bench.py BASE_URL OUTPREFIX [--sets=fid,first64,all256,query] [--batch=64] [--pid=SERVER_PID]
  BASE_URL e.g. http://127.0.0.1:8095. Sends the EmbeddingGemma prompts itself (the server adds none).
  first64 / all256: the first 64 / all 256 chunks, --batch chunks per request (qmd sends up to 64);
    first64 also runs one chunk per request, as ane_bench.py does in-process.
  query: the 10 queries x 10, one per request (3 warm-up requests first); p50 / p90 / min.
  fid: the 60 fidelity texts in one request vs results/ref-st-cpu-fp32.vec.npy (REF_DIR overrides), if present.
  --pid: report the server's current RSS (ps) after the run; its peak RSS comes from /metrics.
Stdlib + numpy. Writes OUTPREFIX.json. Tok/s counts real tokens (usage.prompt_tokens) and includes tokenisation,
JSON and HTTP, unlike ane_bench.py."""
import sys, os, json, time, statistics, subprocess, http.client, urllib.parse, numpy as np

here = os.path.dirname(os.path.abspath(__file__))
args = [x for x in sys.argv[1:] if not x.startswith("--")]
flags = {x.split("=")[0]: (x.split("=", 1)[1] if "=" in x else True) for x in sys.argv[1:] if x.startswith("--")}
if len(args) != 2:
    sys.exit(__doc__)
base, outp = args
sets = (flags.get("--sets") or "fid,first64,all256,query").split(",")
B = int(flags.get("--batch") or 64)
u = urllib.parse.urlsplit(base)
conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=600)  # one keep-alive connection
DP, QP = "title: none | text: ", "task: search result | query: "
with open(os.path.join(here, "../data/corpus.json")) as f:
    C = json.load(f)
docs = [DP + d for d in C["embed"]]
queries = [QP + q for q in C["queries"]]


def post(texts):
    conn.request("POST", "/v1/embeddings", json.dumps({"input": texts}), {"Content-Type": "application/json"})
    r = conn.getresponse(); body = r.read()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {body[:300]!r}")
    d = json.loads(body)
    return np.array([x["embedding"] for x in sorted(d["data"], key=lambda x: x["index"])], np.float32), d["usage"]["prompt_tokens"]


def get(path):
    conn.request("GET", path); r = conn.getresponse(); return r.status, r.read().decode()


res = {"base": base, "batch": B}
st, h = get("/health"); res["health"] = json.loads(h)
if st != 200:
    sys.exit(f"server not ready: {h}")


def tput(name, texts, bs, reps):
    post(texts[:4])  # warm the early buckets
    best = None
    for _ in range(reps):
        t0 = time.perf_counter(); toks = 0
        for i in range(0, len(texts), bs):
            toks += post(texts[i:i + bs])[1]
        dt = time.perf_counter() - t0
        r = {"chunks": len(texts), "batch": bs, "requests": -(-len(texts) // bs), "tokens": toks, "s": dt,
             "tok_per_s": toks / dt, "chunks_per_s": len(texts) / dt}
        if not best or r["tok_per_s"] > best["tok_per_s"]:
            best = r
    res[name] = best
    print(f"{name}: {best['tok_per_s']:.0f} tok/s {best['chunks_per_s']:.1f} chunks/s ({best['tokens']} tok, "
          f"{best['requests']} requests of <= {bs}, {best['s']:.2f} s)", flush=True)


if "fid" in sets:
    RD = os.environ.get("REF_DIR", os.path.join(here, "../results"))
    rp = os.path.join(RD, "ref-st-cpu-fp32.vec.npy")
    if os.path.exists(rp):
        T = docs[:50] + queries
        V, _ = post(T); np.save(outp + ".vec.npy", V)
        R = np.load(rp); nt = np.array(json.load(open(os.path.join(RD, "ref-st-cpu-fp32.ntok.json"))))
        c = (V * R).sum(1); d = c[:50]
        res["fid"] = {"docs_min": float(d.min()), "docs_mean": float(d.mean()), "gt512_min": float(d[nt[:50] > 512].min()),
                      "q_min": float(c[50:].min())}
        print("fid", json.dumps(res["fid"]), flush=True)
    else:
        print("fid: skipped, no", rp, flush=True)
if "first64" in sets:
    tput("first64", docs[:64], B, 2)
    tput("first64_single", docs[:64], 1, 2)
if "all256" in sets:
    tput("all256", docs, B, 1)
if "query" in sets:
    for q in queries[:3]:
        post(q)
    lat = []
    for q in queries * 10:
        t0 = time.perf_counter(); post(q); lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    res["query_ms"] = {"n": len(lat), "median": statistics.median(lat), "p90": lat[int(len(lat) * .9) - 1], "min": lat[0]}
    print("query ms (HTTP round trip) median %.2f p90 %.2f min %.2f" % (res["query_ms"]["median"], res["query_ms"]["p90"],
                                                                      res["query_ms"]["min"]), flush=True)
st, m = get("/metrics")
for line in m.splitlines():
    if line.startswith("process_max_rss_bytes"):
        res["server_peak_rss_gb"] = int(float(line.split()[1])) / 1e9
if "--pid" in flags:
    res["server_rss_gb_now"] = int(subprocess.run(["ps", "-o", "rss=", "-p", str(flags["--pid"])], capture_output=True,
                                                  text=True).stdout.strip() or 0) * 1024 / 1e9
print("server peak RSS GB %.2f%s" % (res.get("server_peak_rss_gb", 0),
                                     f", now {res['server_rss_gb_now']:.2f}" if "server_rss_gb_now" in res else ""))
json.dump(res, open(outp + ".json", "w"), indent=1)
