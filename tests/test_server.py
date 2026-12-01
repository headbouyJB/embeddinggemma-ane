"""Tests for server/ane_server.py against bench/ane_embed.py, on the real compiled buckets.

    ANE_TOKENIZER=PATH/TO/tokenizer.json venv/bin/python -m unittest tests.test_server -v

Environment:
  ANE_TOKENIZER     the model's tokenizer.json (required)
  ANE_MODELS        bucket directory (default: pkg/c)
  ANE_TEST_PORT     first of two ports used (default: 18195; the --truncate server uses the next one)
  ANE_IDLE_SECONDS  idle period of the crash test (default: 600; 0 skips it)

Starts two servers (default and --truncate) as child processes and stops only those. Loads the buckets a third
time in this process for the reference vectors, so expect about 1.5 GB RSS in total once the ANE cache is warm.
"""
import base64, http.client, json, os, subprocess, sys, threading, time, unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
TOKENIZER = os.environ.get("ANE_TOKENIZER")
MODELS = os.environ.get("ANE_MODELS", os.path.join(ROOT, "pkg/c"))
PORT = int(os.environ.get("ANE_TEST_PORT", "18195"))
IDLE_S = float(os.environ.get("ANE_IDLE_SECONDS", "600"))
COS = 0.9999999
DP, QP = "title: none | text: ", "task: search result | query: "

S = {}  # module state: servers, reference embedder, texts


def call(port, method, path, body=None, timeout=600):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        data = json.dumps(body) if body is not None and not isinstance(body, (bytes, str)) else body
        c.request(method, path, data, {"Content-Type": "application/json"} if data is not None else {})
        r = c.getresponse(); raw = r.read()
        ctype = r.getheader("Content-Type", "")
        return r.status, (json.loads(raw) if ctype.startswith("application/json") else raw.decode())
    finally:
        c.close()


def embed(port, texts, **kw):
    st, d = call(port, "POST", "/v1/embeddings", {"input": texts, **kw})
    assert st == 200, (st, d)
    return np.array([x["embedding"] for x in sorted(d["data"], key=lambda x: x["index"])], np.float32), d


def cos(a, b):
    a = np.atleast_2d(a); b = np.atleast_2d(b)
    return (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)


def start_server(port, *extra):
    log = open(os.path.join(S["logdir"], f"server-{port}.log"), "w")
    p = subprocess.Popen([sys.executable, os.path.join(ROOT, "server/ane_server.py"), "--models", MODELS,
                          "--tokenizer", TOKENIZER, "--port", str(port), *extra], stdout=log, stderr=subprocess.STDOUT)
    return p, log


def wait_ready(p, port, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if p.poll() is not None:
            raise RuntimeError(f"server on {port} exited with {p.returncode}")
        try:
            if call(port, "GET", "/health", timeout=5)[0] == 200:
                return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError(f"server on {port} not ready after {timeout} s")


def setUpModule():
    if not TOKENIZER:
        raise unittest.SkipTest("set ANE_TOKENIZER to the model's tokenizer.json")
    S["logdir"] = os.environ.get("ANE_TEST_LOGDIR", os.path.join(ROOT, "results"))
    os.makedirs(S["logdir"], exist_ok=True)
    S["main"] = start_server(PORT)
    S["trunc"] = start_server(PORT + 1, "--truncate")
    # health must report "loading" (503) before every bucket is in
    st, h = 0, None
    for _ in range(50):
        try:
            st, h = call(PORT, "GET", "/health", timeout=5); break
        except OSError:
            time.sleep(0.1)
    S["early_health"] = (st, h)
    print(f"\n  /health right after start: {st} {h}", file=sys.stderr)
    wait_ready(S["main"][0], PORT); wait_ready(S["trunc"][0], PORT + 1)
    from ane_embed import ANEEmbedder
    S["ref"] = ANEEmbedder(MODELS, TOKENIZER)
    from tokenizers import Tokenizer
    S["tk"] = Tokenizer.from_file(TOKENIZER)
    with open(os.path.join(ROOT, "data/corpus.json")) as f:
        C = json.load(f)
    S["fid"] = [DP + d for d in C["embed"][:50]] + [QP + q for q in C["queries"]]
    big = DP + " ".join(C["embed"])
    enc = S["tk"].encode(big)
    S["big"] = big
    S["prefix"] = lambda n: big[:enc.offsets[n][1]]  # text of about n tokens (+ <bos>/<eos>)
    S["refvec"] = {}


def tearDownModule():
    for k in ("main", "trunc"):
        if k in S:
            p, log = S[k]
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(20)
                except subprocess.TimeoutExpired:
                    p.kill()
            log.close()


def ref(text):
    v = S["refvec"].get(text)
    if v is None:
        v = S["refvec"][text] = S["ref"].embed(text)
    return v


def bucket_texts():
    """One text per bucket, each a little under that bucket's length."""
    out, prev = [], 0
    for b in S["ref"].buckets:
        t = S["prefix"](b - 12)
        n = len(S["tk"].encode(t).ids)
        assert prev < n <= b, (b, n)
        out.append(t); prev = b
    return out


class TestShape(unittest.TestCase):
    def test_health_and_models(self):
        st, h = S["early_health"]
        self.assertIn(st, (200, 503))
        if st == 503:
            self.assertEqual(h["status"], "loading")
        st, h = call(PORT, "GET", "/health")
        self.assertEqual((st, h["status"], h["max_tokens"]), (200, "ok", 1536))
        self.assertEqual(len(h["buckets"]), 10)
        st, m = call(PORT, "GET", "/v1/models")
        self.assertEqual(st, 200)
        self.assertEqual(m["object"], "list")
        self.assertEqual(m["data"][0]["object"], "model")
        self.assertEqual(m["data"][0]["id"], "embeddinggemma-300m-ane")

    def test_response_shape(self):
        texts = [QP + "how do I run the tests", DP + "pytest runs the tests in tests/"]
        V, d = embed(PORT, texts, model="my-model")
        self.assertEqual(d["object"], "list")
        self.assertEqual(d["model"], "my-model")  # the request's model is echoed (qmd checks it)
        self.assertEqual([x["index"] for x in d["data"]], [0, 1])
        self.assertTrue(all(x["object"] == "embedding" for x in d["data"]))
        self.assertEqual(V.shape, (2, 768))
        np.testing.assert_allclose(np.linalg.norm(V, axis=1), 1, atol=1e-6)
        ntok = sum(len(S["tk"].encode(t).ids) for t in texts)
        self.assertEqual(d["usage"], {"prompt_tokens": ntok, "total_tokens": ntok})
        V1, d1 = embed(PORT, texts[0])  # a bare string
        self.assertEqual(d1["model"], "embeddinggemma-300m-ane")
        self.assertTrue(np.array_equal(V1[0], V[0]))

    def test_base64(self):
        t = QP + "base64 please"
        V, _ = embed(PORT, [t])
        st, d = call(PORT, "POST", "/v1/embeddings", {"input": [t], "encoding_format": "base64"})
        self.assertEqual(st, 200)
        b = np.frombuffer(base64.b64decode(d["data"][0]["embedding"]), "<f4")
        self.assertTrue(np.array_equal(b, V[0]))

    def test_dimensions(self):
        t = DP + "matryoshka truncation"
        V, _ = embed(PORT, [t])
        for k in (512, 256, 128):
            Vk, _ = embed(PORT, [t], dimensions=k)
            self.assertEqual(Vk.shape, (1, k))
            np.testing.assert_allclose(Vk[0], V[0, :k] / np.linalg.norm(V[0, :k]), atol=1e-7)
        for bad in (300, 0, 1024, "256", True, 256.0):
            st, d = call(PORT, "POST", "/v1/embeddings", {"input": t, "dimensions": bad})
            self.assertEqual(st, 400, bad); self.assertEqual(d["error"]["param"], "dimensions")

    def test_bad_requests(self):
        for body, param in (({"input": []}, "input"), ({"input": [""]}, "input"), ({"input": [1, 2, 3]}, "input"),
                            ({"input": "x", "encoding_format": "int8"}, "encoding_format"), ({}, "input")):
            st, d = call(PORT, "POST", "/v1/embeddings", body)
            self.assertEqual(st, 400, body); self.assertEqual(d["error"]["param"], param, body)
        st, d = call(PORT, "POST", "/v1/embeddings", b"{not json")
        self.assertEqual(st, 400)
        self.assertEqual(call(PORT, "GET", "/nope")[0], 404)
        self.assertEqual(call(PORT, "POST", "/v1/nope", {"input": "x"})[0], 404)

    def test_metrics(self):
        embed(PORT, [QP + "count me"])
        st, m = call(PORT, "GET", "/metrics")
        self.assertEqual(st, 200)
        for k in ("ane_embed_requests_total", "ane_embed_tokens_total", "ane_embed_request_seconds_sum", "ane_embed_ready 1"):
            self.assertIn(k, m)


class TestVectors(unittest.TestCase):
    def test_matches_ane_embed(self):
        V, d = embed(PORT, S["fid"])  # 50 chunks (29 over 512 tokens) + 10 queries in one request
        R = np.stack([ref(t) for t in S["fid"]])
        c = cos(V, R)
        print(f"\n  server vs ane_embed.py, 60 fidelity texts: min cos {c.min():.9f}, bit-identical {np.array_equal(V, R)}")
        self.assertGreaterEqual(c.min(), COS)
        self.assertEqual(d["usage"]["prompt_tokens"], sum(len(S["tk"].encode(t).ids) for t in S["fid"]))

    def test_every_bucket(self):
        T = bucket_texts()
        V, _ = embed(PORT, T)
        self.assertGreaterEqual(cos(V, np.stack([ref(t) for t in T])).min(), COS)

    def test_batch_equals_single(self):
        T = S["fid"][::3] + bucket_texts()[::-1]  # mixed lengths, out of order
        Vb, _ = embed(PORT, T)
        Vs = np.stack([embed(PORT, t)[0][0] for t in T])
        print(f"\n  batch vs single, {len(T)} texts: bit-identical {np.array_equal(Vb, Vs)}, min cos {cos(Vb, Vs).min():.9f}")
        self.assertGreaterEqual(cos(Vb, Vs).min(), COS)

    def test_concurrent_clients(self):
        T = S["fid"] + bucket_texts()
        R = {t: ref(t) for t in T}
        errs, worst, lock, go = [], [1.0], threading.Lock(), threading.Barrier(8)

        def client(k):
            rng = np.random.default_rng(k)
            go.wait()  # all 8 connect at once (a new connection per request)
            try:
                for _ in range(12):
                    n = int(rng.choice([1, 1, 3, 8]))
                    pick = [T[i] for i in rng.choice(len(T), n, replace=False)]
                    V, _ = embed(PORT, pick if n > 1 else pick[0])
                    c = cos(V, np.stack([R[t] for t in pick])).min()
                    with lock:
                        worst[0] = min(worst[0], c)
            except Exception as e:  # noqa: BLE001
                with lock:
                    errs.append(repr(e))

        th = [threading.Thread(target=client, args=(k,)) for k in range(8)]
        t0 = time.time()
        [t.start() for t in th]; [t.join() for t in th]
        print(f"\n  8 clients x 12 requests: {time.time() - t0:.1f} s, min cos {worst[0]:.9f}, errors {len(errs)}")
        self.assertEqual(errs, [])
        self.assertGreaterEqual(worst[0], COS)


class TestLength(unittest.TestCase):
    def test_too_long_is_400(self):
        t = S["prefix"](2000)
        n = len(S["tk"].encode(t).ids)
        st, d = call(PORT, "POST", "/v1/embeddings", {"input": [QP + "short", t]})
        self.assertEqual(st, 400)
        self.assertEqual(d["error"]["param"], "input")
        self.assertIn(f"input[1] is {n} tokens", d["error"]["message"])
        self.assertIn("1536", d["error"]["message"])
        # exactly at the largest bucket is fine
        t1536 = next(S["prefix"](k) for k in range(1534, 1500, -1) if len(S["tk"].encode(S["prefix"](k)).ids) <= 1536)
        V, d = embed(PORT, [t1536])
        self.assertLessEqual(d["usage"]["prompt_tokens"], 1536)

    def test_truncate(self):
        t = S["prefix"](2000)
        full = S["tk"].encode(t).ids
        V, d = embed(PORT + 1, [QP + "short", t])
        self.assertEqual(d["usage"]["prompt_tokens"], len(S["tk"].encode(QP + "short").ids) + 1536)
        ids = full[:1535] + [full[-1]]  # <bos> + the first 1,534 text tokens + <eos>
        self.assertEqual(full[-1], 1)
        r = S["ref"]._embed_ids(ids)
        self.assertGreaterEqual(cos(V[1], r)[0], COS)
        st, m = call(PORT + 1, "GET", "/v1/models")
        self.assertTrue(m["data"][0]["truncate"])
        st, mt = call(PORT + 1, "GET", "/metrics")
        self.assertIn("ane_embed_truncated_inputs_total 1", mt)
        # inputs that fit are unchanged by --truncate
        T = S["fid"][:5]
        Vt, _ = embed(PORT + 1, T)
        self.assertGreaterEqual(cos(Vt, np.stack([ref(x) for x in T])).min(), COS)


@unittest.skipUnless(IDLE_S > 0, "ANE_IDLE_SECONDS=0")
class TestZIdle(unittest.TestCase):  # "Z": runs last
    def test_idle_then_requests(self):
        """The known Core ML crash needed several loaded models, lingering inputs and idle time (docs/embeddinggemma-300m.md, Known issues)."""
        T = bucket_texts() + S["fid"][-10:]
        V0, _ = embed(PORT, T)  # leaves a lingering input on every bucket
        for t in T:
            embed(PORT, t)
        p = S["main"][0]
        print(f"\n  idle {IDLE_S:.0f} s (server pid {p.pid}) ...", flush=True)
        t_end = time.time() + IDLE_S
        while time.time() < t_end:
            self.assertIsNone(p.poll(), "server died while idle")
            time.sleep(min(10, max(0.0, t_end - time.time())))
        self.assertIsNone(p.poll(), "server died while idle")
        V1, _ = embed(PORT, T)
        V2 = np.stack([embed(PORT, t)[0][0] for t in T])
        self.assertGreaterEqual(cos(V1, V0).min(), COS)
        self.assertGreaterEqual(cos(V2, V0).min(), COS)
        time.sleep(5)
        self.assertIsNone(p.poll(), "server died after the idle period")
        S["main"][1].flush()
        with open(S["main"][1].name) as f:
            self.assertNotIn("Fatal Python error", f.read())
        print(f"  after idle: {len(T)} texts batched + single, min cos {min(cos(V1, V0).min(), cos(V2, V0).min()):.9f}, server alive")


if __name__ == "__main__":
    unittest.main(verbosity=2)
