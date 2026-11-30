"""Server load test: text query latency alone and while image batches are embedded; lazy vision load; image
throughput through HTTP; server RSS. Starts its own server process (and stops only that PID).
usage: load_test.py VISION_CU OUT.json [--secs 40] [--port 18096]"""
import base64, http.client, json, os, signal, subprocess, sys, threading, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import cases as K

args = [a for a in sys.argv[1:] if not a.startswith("--")]
fl = dict((a.split("=", 1) + [""])[:2] for a in sys.argv[1:] if a.startswith("--"))
VCU, OUT = args[0], args[1]; SECS = float(fl.get("--secs", 40)); PORT = int(fl.get("--port", 18096))
log = open(OUT + ".server.log", "w")
srv = subprocess.Popen([sys.executable, os.path.join(ROOT, "server", "eg2_server.py"), "--text-models", "pkg/c",
                        "--vision-model", fl.get("--vision", "pkg/v/eg2-vision-2520.mlmodelc"), "--weights", "weights", "--port", str(PORT),
                        "--vision-cu", VCU, "--vision-idle-s", "0"], cwd=ROOT, stdout=log, stderr=log)
rss = [0]; rss_tree = [0]; stop_rss = threading.Event()


def sample_rss():
    while not stop_rss.wait(0.25):
        try:
            kids = subprocess.run(["pgrep", "-P", str(srv.pid)], capture_output=True, text=True).stdout.split()   # our server's children
            out = subprocess.run(["ps", "-o", "rss=", "-p", ",".join([str(srv.pid)] + kids)], capture_output=True, text=True).stdout.split()
            r = int(subprocess.run(["ps", "-o", "rss=", "-p", str(srv.pid)], capture_output=True, text=True).stdout.strip() or 0)
            rss[0] = max(rss[0], r); rss_tree[0] = max(rss_tree[0], sum(int(x) for x in out))
        except ValueError:
            pass


threading.Thread(target=sample_rss, daemon=True).start()


def conn():
    return http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)


def get(path):
    c = conn(); c.request("GET", path); r = c.getresponse(); b = r.read(); c.close(); return r.status, b


def post(c, body):
    t = time.perf_counter()
    c.request("POST", "/v1/embeddings", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse(); b = r.read()
    assert r.status == 200, b[:200]
    return time.perf_counter() - t


res = {"vision_cu": VCU}
try:
    t0 = time.time()
    while True:
        try:
            if get("/health")[0] == 200:
                break
        except OSError:
            pass
        if srv.poll() is not None or time.time() - t0 > 900:
            raise SystemExit("server did not come up")
        time.sleep(0.2)
    res["text_ready_s"] = time.time() - t0
    TJ = json.load(open(os.path.join(ROOT, "results", "tokens.json")))
    queries = TJ["queries"]   # the 10 public queries, query prompt included
    qc = conn()
    for q in queries: post(qc, {"input": q})
    base = [post(qc, {"input": queries[i % 10]}) for i in range(200)]
    imgs = [base64.b64encode(open(os.path.join(K.DATA, f), "rb").read()).decode() for f in K.images()]
    ic = conn()
    t = time.perf_counter(); post(ic, {"input": {"image": imgs[0]}, "prompt": "document"}); res["first_image_request_s"] = time.perf_counter() - t
    res["vision_load_s"] = json.loads(get("/health")[1])["vision"]["last_load_s"]
    t = time.perf_counter(); post(ic, {"input": {"image": imgs[1]}, "prompt": "document"}); res["warm_single_image_request_s"] = time.perf_counter() - t
    # under load: image batches back to back on one connection, text queries every 50 ms on another
    done = threading.Event(); nimg = [0]; tb = [0.0]

    def image_load():
        c = conn(); t0 = time.perf_counter()
        while not done.is_set():
            post(c, {"input": [{"image": x} for x in imgs], "prompt": "document"}); nimg[0] += len(imgs)
        tb[0] = time.perf_counter() - t0
    th = threading.Thread(target=image_load); th.start()
    time.sleep(2.0)
    loaded = []; t_end = time.time() + SECS
    while time.time() < t_end:
        loaded.append(post(qc, {"input": queries[len(loaded) % 10]})); time.sleep(0.05)
    done.set(); th.join()
    pct = lambda a: {"p50": float(np.percentile(a, 50) * 1000), "p90": float(np.percentile(a, 90) * 1000),
                     "p99": float(np.percentile(a, 99) * 1000), "max": float(np.max(a) * 1000), "n": len(a)}
    res["query_ms_idle"] = pct(base); res["query_ms_during_images"] = pct(loaded)
    res["images_per_s_http_batches"] = nimg[0] / tb[0]
    m = get("/metrics")[1].decode()
    res["metrics_max_rss_gb"] = int([l for l in m.splitlines() if l.startswith("process_max_rss_bytes")][0].split()[1]) / 1e9
finally:
    t = time.time(); srv.send_signal(signal.SIGTERM)
    try:
        res["exit_code"] = srv.wait(120); res["shutdown_s"] = time.time() - t
    except subprocess.TimeoutExpired:
        srv.kill(); res["exit_code"] = "killed"
    stop_rss.set(); res["server_peak_rss_gb_ps"] = rss[0] / 1048576; res["server_plus_vision_child_peak_rss_gb"] = rss_tree[0] / 1048576
    json.dump(res, open(OUT, "w"), indent=1); print("LOADTEST", json.dumps(res), flush=True)
