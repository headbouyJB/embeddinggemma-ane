"""Scheduling, lazy-load, admission and HTTP-edge tests for server/eg2_server.py with stubbed models (no Core ML).

    ../venv/bin/python -m unittest tests.test_eg2_stub -v      (from eg2/)

The text worker's and vision worker's _load/_predict are replaced: text predicts sleep 5 ms, vision predicts sleep
VISION_S. Needs numpy and Pillow. The HTTP cases also need the model's tokenizer.json (weights/tokenizer.json from
bench/prepare_weights.py, or EG2_TOKENIZER=path) and the tokenizers package; without them they are skipped.
"""
import atexit, base64, http.client, io, json, os, shutil, socket, sys, tempfile, threading, time, unittest
from types import SimpleNamespace
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "server"))
import eg2_server as A  # noqa: E402
import eg2_mm as MM  # noqa: E402

TEXT_S, VISION_S = 0.005, 0.15
TOK = os.environ.get("EG2_TOKENIZER") or os.path.join(ROOT, "weights", "tokenizer.json")


def png(w=64, h=48, color=(200, 30, 30), mode="RGB"):
    from PIL import Image
    b = io.BytesIO(); Image.new(mode, (w, h), color).save(b, "PNG"); return b.getvalue()


def b64(data):
    return base64.b64encode(data).decode()


def marker_bin(md):
    """bytes laid out like a compiled bucket's coremldata.bin user_defined_metadata (protobuf map entries)"""
    out = b"\x0a\x03\x39\x2e\x30"   # some unrelated leading field
    for k, v in md.items():
        e = b"\n" + bytes([len(k)]) + k.encode() + b"\x12" + bytes([len(v)]) + v.encode()
        out += b"\xa2\x06" + bytes([len(e)]) + e
    return out


MARK = {"eg2.attn": "mqa-fold", "eg2.converter": "2"}


def model_dir(buckets=None):
    """stub bucket directories holding only a coremldata.bin; default: 64-1024 marked, 2048 unmarked (an old build)"""
    d = tempfile.mkdtemp(prefix="eg2-stub-")
    atexit.register(shutil.rmtree, d, True)
    if buckets is None:
        buckets = {64: MARK, 384: MARK, 512: MARK, 1024: MARK, 2048: None}
    for S, md in buckets.items():
        p = os.path.join(d, f"eg2-{S}.mlmodelc"); os.mkdir(p)
        if md is not None:
            with open(os.path.join(p, "coremldata.bin"), "wb") as f:
                f.write(marker_bin(dict(md, **{"eg2.seq": str(S)})))
    return d


class StubText(A.TextWorker):
    def __init__(self, adm, slice_n=8, low_every=4, gate=None):
        super().__init__(model_dir(), "unused", slice_n, low_every, adm)
        self.trace, self.gate = [], gate

    def _load(self):
        self.loaded, self.load_s = len(self.buckets), 0.0
        self.ready.set()

    def _predict(self, item):
        if self.gate is not None:
            self.gate.wait()
        time.sleep(TEXT_S)
        self.trace.append((tuple(item.ids), len(item.softs)))
        v = np.zeros(768, np.float32); v[0] = 1
        return v, next(b for b in self.buckets if b >= len(item.ids))


class StubVision(A.VisionWorker):
    def __init__(self, text, adm, idle_s=0.0):
        super().__init__("unused", "unused", "ane", idle_s, text, adm)
        self.trace = []

    def _load(self):
        time.sleep(0.05); self.model = SimpleNamespace(close=lambda: None); self.loads += 1; self.state = "ready"; self.last_load_s = 0.05

    def _predict(self, patches, Hp, Wp):
        time.sleep(VISION_S); self.trace.append(time.perf_counter())
        return np.zeros((Hp * Wp // 9, 512), np.float32)


def wait_for(cond, timeout=10):
    t0 = time.time()
    while not cond():
        if time.time() - t0 > timeout:
            raise AssertionError("timed out")
        time.sleep(0.002)


def mk_job(ids_list, n_images=0):
    items = []
    for ids in ids_list:
        imgs = [(np.zeros((2304, 768), np.float32), 48, 48)] * n_images
        items.append(A.Item(list(ids), imgs))
    return A.Job(items)


class TestScheduling(unittest.TestCase):
    def setUp(self):
        self.adm = A.Admission(64)
        self.t = StubText(self.adm); self.v = StubVision(self.t, self.adm)
        self.t.start(); self.v.start(); self.t.ready.wait(5)

    def tearDown(self):
        self.v.stop(); self.v.join(5); self.t.stop(); self.t.join(5)

    def submit(self, job, image):
        self.adm.acquire()
        (self.v.submit(job) if image else self.t.submit(job, "high"))
        return job

    def test_text_query_not_stuck_behind_photo_batch(self):
        photos = self.submit(mk_job([[2, 7, 1]] * 8, n_images=1), True)   # 8 images, ~1.2 s of vision work
        wait_for(lambda: len(self.v.trace) >= 1)
        t0 = time.perf_counter()
        q = self.submit(mk_job([[2, 9, 1]]), False)
        self.assertTrue(q.done.wait(5))
        dt = time.perf_counter() - t0
        print(f"\n  text query during an 8-image batch: {dt * 1000:.0f} ms (vision predict {VISION_S * 1000:.0f} ms each)")
        self.assertLess(dt, 0.1)
        self.assertFalse(photos.done.is_set())
        self.assertTrue(photos.done.wait(10))
        self.assertEqual(photos.error, None)
        self.assertTrue(all(n == 1 for ids, n in self.t.trace if ids[1] == 7))  # each image item got its soft tokens

    def test_high_lane_first_but_low_not_starved(self):
        gate = threading.Event()
        self.t.gate = gate
        low = mk_job([[2, 5, 1]] * 2, n_images=1)
        self.adm.acquire(); self.t.submit(low, "low")   # text stage of an image request
        highs = [self.submit(mk_job([[2, 6, 1]] * 8), False) for _ in range(12)]
        gate.set()
        self.assertTrue(low.done.wait(10))
        for h in highs:
            self.assertTrue(h.done.wait(10))
        order = [ids[1] for ids, _ in self.t.trace]
        k = order.index(5)
        print(f"\n  low-lane item ran after {k} high-lane predicts (low-every 4, slice 8)")
        self.assertLessEqual(k, 8 * 5)   # at most --low-every (+1 in flight) slices of 8 before it
        self.assertGreater(k, 0)

    def test_round_robin_across_image_requests(self):
        a = self.submit(mk_job([[2, 7, 1]] * 6, n_images=1), True)
        wait_for(lambda: len(self.v.trace) >= 1)
        b = self.submit(mk_job([[2, 8, 1]], n_images=1), True)
        self.assertTrue(b.done.wait(5))
        print(f"\n  single-image request behind a 6-image one finished after {len(self.v.trace)} vision predicts")
        self.assertLessEqual(len(self.v.trace), 3)
        self.assertTrue(a.done.wait(10))


class TestLazyVision(unittest.TestCase):
    def test_lazy_load_and_idle_unload(self):
        adm = A.Admission(8)
        t = StubText(adm); v = StubVision(t, adm, idle_s=0.3); t.start(); v.start(); t.ready.wait(5)
        try:
            adm.acquire(); j = mk_job([[2, 9, 1]]); t.submit(j, "high"); j.done.wait(5)
            self.assertEqual((v.loads, v.state), (0, "unloaded"))   # text never loads vision
            adm.acquire(); j = mk_job([[2, 7, 1]], 1); v.submit(j); self.assertTrue(j.done.wait(5))
            self.assertEqual(v.loads, 1)
            wait_for(lambda: v.state == "unloaded", 3)
            self.assertEqual(v.unloads, 1)
            adm.acquire(); j = mk_job([[2, 7, 1]], 1); v.submit(j); self.assertTrue(j.done.wait(5))
            self.assertEqual(v.loads, 2)
        finally:
            v.stop(); v.join(5); t.stop(); t.join(5)

    def test_vision_failure_fails_request_not_server(self):
        adm = A.Admission(8)
        t = StubText(adm); v = StubVision(t, adm)
        v._predict = lambda *a: (_ for _ in ()).throw(RuntimeError("boom"))
        t.start(); v.start(); t.ready.wait(5)
        try:
            adm.acquire(); j = mk_job([[2, 7, 1]], 1); v.submit(j)
            self.assertTrue(j.done.wait(5)); self.assertIn("boom", j.error)
            wait_for(lambda: adm.outstanding == 0)
            adm.acquire(); j = mk_job([[2, 9, 1]]); t.submit(j, "high"); self.assertTrue(j.done.wait(5)); self.assertIsNone(j.error)
        finally:
            v.stop(); v.join(5); t.stop(); t.join(5)


class _Boom(BaseException):
    """escapes the worker's per-request except Exception, as an unexpected fatal error would"""


class TestWorkerFailures(unittest.TestCase):
    def test_dead_vision_worker_fails_jobs_with_503_and_refuses_new_ones(self):
        adm = A.Admission(8)
        t = StubText(adm); v = StubVision(t, adm)

        def boom():
            raise _Boom("fatal")
        v._load = boom
        t.start(); v.start(); t.ready.wait(5)
        try:
            adm.acquire(); j = mk_job([[2, 7, 1]], 1); v.submit(j)
            self.assertTrue(j.done.wait(5))
            self.assertEqual(j.status, 503); self.assertIn("vision worker stopped", j.error)
            v.join(5); self.assertFalse(v.is_alive()); self.assertIn("fatal", v.failed)
            with self.assertRaises(A.ShuttingDown):
                v.submit(mk_job([[2, 7, 1]], 1))
            self.assertEqual(adm.outstanding, 0)
            adm.acquire(); j = mk_job([[2, 9, 1]]); t.submit(j, "high"); self.assertTrue(j.done.wait(5))   # text still works
        finally:
            t.stop(); t.join(5)

    def test_submit_after_stop_is_refused(self):
        adm = A.Admission(8)
        t = StubText(adm); v = StubVision(t, adm); t.start(); v.start(); t.ready.wait(5)
        v.stop(); v.join(5); t.stop(); t.join(5)
        with self.assertRaises(A.ShuttingDown):
            t.submit(mk_job([[2, 9, 1]]), "high")
        with self.assertRaises(A.ShuttingDown):
            v.submit(mk_job([[2, 7, 1]], 1))


class TestShutdown(unittest.TestCase):
    def test_drain_finishes_image_and_text_requests(self):
        adm = A.Admission(8)
        t = StubText(adm); v = StubVision(t, adm); t.start(); v.start(); t.ready.wait(5)
        adm.acquire(); a = mk_job([[2, 7, 1]] * 3, 1); v.submit(a)
        adm.acquire(); b = mk_job([[2, 9, 1]] * 4); t.submit(b, "high")
        wait_for(lambda: len(v.trace) >= 1)
        with adm.lock:
            adm.stopping = True
        with self.assertRaises(A.ShuttingDown):
            adm.acquire()
        v.stop(); v.join(10); t.stop(); t.join(10)   # the server's order: vision first, then text
        self.assertTrue(a.done.is_set() and b.done.is_set())
        self.assertEqual((a.error, b.error, a.pos, b.pos), (None, None, 3, 4))
        self.assertFalse(t.is_alive() or v.is_alive())
        self.assertEqual(adm.outstanding, 0)


class TestBucketMarker(unittest.TestCase):
    """only buckets with the eg2.attn=mqa-fold build marker are served; an unmarked 2048 never is"""

    def worker(self, buckets, allow=False):
        return A.TextWorker(model_dir(buckets), "unused", 8, 4, A.Admission(4), allow_unmarked=allow)

    def test_marker_parsing(self):
        d = model_dir({512: MARK})
        self.assertEqual(A.bucket_marker(os.path.join(d, "eg2-512.mlmodelc")), dict(MARK, **{"eg2.seq": "512"}))
        self.assertEqual(A.bucket_marker(d), {})                       # no coremldata.bin: no marker
        # fails closed: random bytes, a truncated entry, or a value cut short never read as a valid marker
        for i, junk in enumerate((os.urandom(4096), marker_bin(MARK)[:-3], b"\n\x08eg2.attn\x12\x08mqa-fo")):
            p = os.path.join(d, f"eg2-{9000 + i}.mlmodelc"); os.mkdir(p)
            with open(os.path.join(p, "coremldata.bin"), "wb") as f:
                f.write(junk)
            self.assertFalse(A.marker_ok(A.bucket_marker(p)), i)
        self.assertTrue(A.marker_ok(MARK))
        for bad in ({}, {"eg2.attn": "repeat", "eg2.converter": "2"}, {"eg2.attn": "mqa-fold", "eg2.converter": "1"},
                    {"eg2.attn": "mqa-fold"}, {"eg2.attn": "mqa-fold", "eg2.converter": "x"}):
            self.assertFalse(A.marker_ok(bad), bad)

    def test_marked_2048_is_served_unmarked_and_wrong_forms_are_skipped(self):
        with self.assertLogs("eg2_server", "WARNING") as cm:
            w = self.worker({512: MARK, 1792: None, 2048: MARK, 2304: {"eg2.attn": "repeat", "eg2.converter": "2"},
                             3072: {"eg2.attn": "mqa-fold", "eg2.converter": "1"}})
        self.assertEqual(w.buckets, [512, 2048])
        self.assertEqual(sorted(w.skipped), [1792, 2304, 3072])
        self.assertEqual(sum("SKIPPED" in m for m in cm.output), 3)

    def test_allow_unmarked_never_loads_an_unmarked_bucket_near_2048(self):
        with self.assertLogs("eg2_server", "WARNING") as cm:
            w = self.worker({512: None, 1792: None, 1984: None, 1985: None, 2016: None, 2048: None, 2112: None, 2113: None,
                             2304: {"eg2.attn": "repeat", "eg2.converter": "2"}}, allow=True)
        self.assertEqual(w.buckets, [512, 1792, 1984, 2113])           # loaded with a warning each
        self.assertEqual(sorted(w.skipped), [1985, 2016, 2048, 2112, 2304])   # the window 1985..2112; a wrong marker
        self.assertEqual(sum("--allow-unmarked-buckets" in m for m in cm.output), 4)
        self.assertTrue(any("move it out of --text-models" in m for m in cm.output))

    def test_nothing_servable_is_an_error(self):
        with self.assertLogs("eg2_server", "WARNING"), self.assertRaises(FileNotFoundError) as cm:
            self.worker({2048: None, 512: None})
        self.assertIn("skipped", str(cm.exception))


class TestPromptRules(unittest.TestCase):
    """the prompt order (request 'prompt' > model alias > --default-prompt) and the prefix pattern; no tokenizer needed"""

    def test_precedence(self):
        Q, D = A.PROMPTS["query"], A.PROMPTS["document"]
        r = A.resolve_prompt
        self.assertEqual(r(None, "embeddinggemma-2-ane", None), "")           # no flag, plain name: unchanged (nothing added)
        self.assertEqual(r(None, "embeddinggemma-2-query", None), Q)
        self.assertEqual(r(None, "embeddinggemma-2-document", None), D)
        self.assertEqual(r(None, "embeddinggemma-2-ane", "document"), D)       # the default applies to the plain name
        self.assertEqual(r(None, "embeddinggemma-2-query", "document"), Q)     # the alias beats the default
        self.assertEqual(r("document", "embeddinggemma-2-query", "query"), D)  # the request beats the alias
        self.assertEqual(r("none", "embeddinggemma-2-query", None), "")        # "none" and "" are an explicit no-prompt
        self.assertEqual(r("", "embeddinggemma-2-query", "query"), "")
        self.assertEqual(r(None, "x", "none"), "")
        self.assertEqual(r("my: ", "x", "query"), "my: ")                       # literals pass through
        self.assertEqual(r(None, "x", "lit: "), "lit: ")

    def test_prefix_pattern(self):
        m = A.EG_PREFIX_RE.match
        for t in ("task: search result | query: x", "task: question answering | query: x", "title: none | text: x",
                  "title: My notes | text: x", "task: code retrieval | query: ",
                  # no space after the colon: followed directly by text, or at the very end
                  "task: search result | query:x", "task: search result | query:", "title: none | text:body", "title: none | text:"):
            self.assertTrue(m(t), t)
        for t in ("x", " task: search result | query: x", "Task: search result | query: x", "title: none text: x",
                  "the title: none | text: x", "task: a\nb | query: x", "title: a\nb | text: x"):
            self.assertFalse(m(t), t)


def _have_tokenizer():
    try:
        import tokenizers  # noqa: F401
    except ImportError:
        return False
    return os.path.isfile(TOK)


@unittest.skipUnless(_have_tokenizer(), "needs the tokenizers package and the EG2 tokenizer.json (weights/ or EG2_TOKENIZER)")
class TestHTTPStub(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer
        cls.gate = threading.Event(); cls.gate.set()
        cls.adm = A.Admission(4)
        cls.t = StubText(cls.adm, gate=cls.gate); cls.v = StubVision(cls.t, cls.adm)
        cls.t.start(); cls.v.start(); cls.t.ready.wait(5)
        cfg = SimpleNamespace(log_requests=False, max_body_bytes=1 << 20, max_inputs=64, max_images=4, max_images_per_input=2,
                              resize="pil", model_name="stub", started=time.time(), max_queue=4)

        class H(A.Handler):
            pass
        H.cfg, H.text, H.vision, H.adm, H.tk, H.metrics = cfg, cls.t, cls.v, cls.adm, Tokenizer.from_file(TOK), A.Metrics()
        cls.H = H
        cls.httpd = A.Server(("127.0.0.1", 0), H)
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.gate.set(); cls.httpd.shutdown(); cls.v.stop(); cls.v.join(5); cls.t.stop(); cls.t.join(5)

    def req(self, method, path, body=None, headers=None, raw=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            data = raw if raw is not None else (json.dumps(body) if body is not None else None)
            c.request(method, path, data, headers or {"Content-Type": "application/json"})
            r = c.getresponse(); out = r.read()
            return r.status, out.decode()
        finally:
            c.close()

    def ids_of_last(self):
        return list(self.t.trace[-1][0])

    def test_text_image_and_mixed(self):
        st, body = self.req("POST", "/v1/embeddings", {"input": ["hello", {"image": b64(png())},
                                                                  {"text": "a red box", "image": "data:image/png;base64," + b64(png())}],
                                                       "dimensions": 256})
        self.assertEqual(st, 200, body)
        d = json.loads(body)
        self.assertEqual(len(d["data"]), 3); self.assertEqual(len(d["data"][0]["embedding"]), 256)
        self.assertEqual(d["usage"]["images"], 2)

    def test_part_order_and_prompt(self):
        img = b64(png(96, 96))
        for parts, first_after_prompt in (({"text": "cat", "image": img}, "text"), ({"image": img, "text": "cat"}, "image")):
            st, body = self.req("POST", "/v1/embeddings", {"input": parts, "prompt": "document"})
            self.assertEqual(st, 200, body)
            ids = self.ids_of_last()
            ref = self.H.tk.encode("title: none | text: ").ids
            self.assertEqual(ids[:len(ref) - 2], ref[:-2])   # <bos> + prompt (its trailing space may merge with the text)
            boi = ids.index(MM.IMG_ID) - 1
            self.assertEqual(ids[boi], 255999)
            self.assertEqual(ids.count(MM.IMG_ID), 256)      # small images are upscaled to the budget: 96x96 -> 768x768
            # image first: <bos> prompt-with-trailing-space-token <|image> ...; text first: "... text: cat" <|image>
            self.assertEqual(ids[:boi + 1] == ref[:-1] + [255999], first_after_prompt == "image")
            self.assertEqual(ids[-3:], [MM.IMG_ID, 258882, 1] if first_after_prompt == "text" else ids[-3:])

    def test_content_parts_and_image_url(self):
        st, body = self.req("POST", "/v1/embeddings", {"input": [[{"type": "text", "text": "chart"},
                                                                  {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64(png())}},
                                                                  {"type": "text", "text": "end"}]]})
        self.assertEqual(st, 200, body)

    def test_urls_never_fetched(self):
        for bad in ("http://example.invalid/x.png", "https://example.invalid/x.png", "file:///etc/hosts", "ftp://h/x"):
            st, body = self.req("POST", "/v1/embeddings", {"input": {"image": bad}})
            self.assertEqual(st, 400, bad); self.assertIn("never fetched", body)
        st, body = self.req("POST", "/v1/embeddings", {"input": {"image": "/etc/hosts"}})   # treated as (bad) base64, never opened
        self.assertEqual(st, 400)
        st, body = self.req("POST", "/v1/embeddings", {"input": {"image": "/9j/" + b64(png())[4:]}})  # base64 may start with '/'
        self.assertNotIn("never fetched", body)
        st, body = self.req("POST", "/v1/embeddings", {"input": [[{"type": "image_url", "image_url": {"url": "https://example.invalid/a.png"}}]]})
        self.assertEqual(st, 400); self.assertIn("never fetched", body)

    def test_bad_images(self):
        st, body = self.req("POST", "/v1/embeddings", {"input": {"image": "!!!notbase64"}})
        self.assertEqual(st, 400); self.assertIn("base64", body)
        st, body = self.req("POST", "/v1/embeddings", {"input": {"image": b64(b"not an image at all")}})
        self.assertEqual(st, 400); self.assertIn("cannot decode", body)
        st, body = self.req("POST", "/v1/embeddings", {"input": [{"image": b64(png())}] * 5})
        self.assertEqual(st, 400); self.assertIn("--max-images", body)
        st, body = self.req("POST", "/v1/embeddings", {"input": [[{"type": "image", "image": b64(png())}] * 3]})
        self.assertEqual(st, 400); self.assertIn("per-input", body)
        st, body = self.req("POST", "/v1/embeddings", {"input": {"video": "x"}})
        self.assertEqual(st, 400)

    def test_rgba_gray_and_tiny_images_accepted(self):
        for im in (png(mode="RGBA", color=(0, 0, 255, 100)), png(mode="L", color=128), png(3, 2)):
            st, body = self.req("POST", "/v1/embeddings", {"input": {"image": b64(im)}})
            self.assertEqual(st, 200, body)

    def test_multipart_upload(self):
        bnd = "XbOuNdArYx"
        parts = [(b'Content-Disposition: form-data; name="file"; filename="a.png"\r\nContent-Type: image/png\r\n\r\n', png()),
                 (b'Content-Disposition: form-data; name="input"\r\n\r\n', b"some text"),
                 (b'Content-Disposition: form-data; name="prompt"\r\n\r\n', b"document"),
                 (b'Content-Disposition: form-data; name="dimensions"\r\n\r\n', b"128")]
        body = b"".join(b"--" + bnd.encode() + b"\r\n" + h + d + b"\r\n" for h, d in parts) + b"--" + bnd.encode() + b"--\r\n"
        st, out = self.req("POST", "/v1/embeddings", raw=body, headers={"Content-Type": f"multipart/form-data; boundary={bnd}"})
        self.assertEqual(st, 200, out)
        d = json.loads(out)
        self.assertEqual((len(d["data"]), len(d["data"][0]["embedding"]), d["usage"]["images"]), (2, 128, 1))

    def multipart(self, parts, bnd="XbOuNdArYx"):
        body = b"".join(b"--" + bnd.encode() + b"\r\n" + h + d + b"\r\n" for h, d in parts) + b"--" + bnd.encode() + b"--\r\n"
        return self.req("POST", "/v1/embeddings", raw=body, headers={"Content-Type": f"multipart/form-data; boundary={bnd}"})

    def test_multipart_max_inputs(self):
        field = (b'Content-Disposition: form-data; name="input"\r\n\r\n', b"x")
        st, body = self.multipart([field] * 65)   # stub --max-inputs is 64
        self.assertEqual(st, 400, body); self.assertIn("--max-inputs", body)
        st, body = self.multipart([field] * 64)
        self.assertEqual(st, 200, body)

    def test_non_utf8_form_field_is_400(self):
        for name in (b"input", b"prompt", b"dimensions"):
            st, body = self.multipart([(b'Content-Disposition: form-data; name="' + name + b'"\r\n\r\n', b"\xff\xfe\xc3"),
                                       (b'Content-Disposition: form-data; name="input"\r\n\r\n', b"ok")])
            self.assertEqual(st, 400, (name, body)); self.assertIn("UTF-8", body)

    def test_deeply_nested_json_is_400(self):
        raw = '{"input": ' + "[" * 200000 + "]" * 200000 + "}"
        st, body = self.req("POST", "/v1/embeddings", raw=raw)
        self.assertEqual(st, 400, body[:200]); self.assertIn("not valid JSON", body)

    def test_eps_and_unknown_formats_are_400(self):
        eps = b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 10 10\nnewpath 0 0 moveto 10 10 lineto stroke\nshowpage\n"
        for data in (eps, b"\x00\x01\x02 not any image format"):
            st, body = self.req("POST", "/v1/embeddings", {"input": {"image": b64(data)}})
            self.assertEqual(st, 400, body); self.assertIn("accepted formats", body)

    def test_unexpected_error_is_500_and_slot_is_held_during_decode(self):
        seen = []
        orig = self.H._build_items

        def broken(handler, raw_items, prompt, truncate=False):
            seen.append(self.adm.outstanding)   # the request slot is taken before images are decoded
            raise RuntimeError("unexpected")
        self.H._build_items = broken
        try:
            st, body = self.req("POST", "/v1/embeddings", {"input": "x"})
        finally:
            self.H._build_items = orig
        self.assertEqual(st, 500, body); self.assertIn("internal error", body)
        self.assertEqual(seen, [1])
        wait_for(lambda: self.adm.outstanding == 0)
        self.assertEqual(self.req("POST", "/v1/embeddings", {"input": "x"})[0], 200)

    def test_too_many_tokens_is_400(self):
        st, body = self.req("POST", "/v1/embeddings", {"input": "word " * 1200})
        self.assertEqual(st, 400); self.assertIn("maximum is 1024", body)

    def test_content_length_edges(self):
        s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
        try:
            s.sendall(b"POST /v1/embeddings HTTP/1.1\r\nHost: x\r\nContent-Length: -5\r\n\r\n")
            data = s.recv(65536)
        finally:
            s.close()
        self.assertTrue(data.startswith(b"HTTP/1.1 400"), data[:60])
        s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
        try:
            s.sendall(b"POST /v1/embeddings HTTP/1.1\r\nHost: x\r\n\r\n")
            data = s.recv(65536)
        finally:
            s.close()
        self.assertTrue(data.startswith(b"HTTP/1.1 411"), data[:60])
        s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
        try:   # the server answers from the header alone and closes; it never reads the oversized body
            s.sendall(b"POST /v1/embeddings HTTP/1.1\r\nHost: x\r\nContent-Length: 99999999\r\n\r\n")
            data = s.recv(65536)
        finally:
            s.close()
        self.assertTrue(data.startswith(b"HTTP/1.1 413"), data[:60])

    def test_fifth_concurrent_request_gets_503_and_metrics(self):
        self.gate.clear()
        out = []
        th = [threading.Thread(target=lambda: out.append(self.req("POST", "/v1/embeddings", {"input": "x"})[0])) for _ in range(4)]
        [x.start() for x in th]
        wait_for(lambda: self.adm.outstanding == 4)
        st, body = self.req("POST", "/v1/embeddings", {"input": "x"})
        self.assertEqual(st, 503); self.assertIn("--max-queue", body)
        st, m = self.req("GET", "/metrics")
        self.assertIn("eg2_requests_outstanding 4", m)
        self.gate.set(); [x.join(10) for x in th]
        self.assertEqual(out, [200] * 4)
        wait_for(lambda: self.adm.outstanding == 0)

    def test_prompt_aliases_default_and_guard(self):
        enc = lambda t: self.H.tk.encode(t).ids   # noqa: E731
        Q, D = A.PROMPTS["query"], A.PROMPTS["document"]
        cases = [({"input": "how to run tests"}, enc("how to run tests")),                      # unchanged default
                 ({"input": "how to run tests", "model": "embeddinggemma-2-query"}, enc(Q + "how to run tests")),
                 ({"input": "a doc", "model": "embeddinggemma-2-document"}, enc(D + "a doc")),
                 ({"input": "a doc", "model": "embeddinggemma-2-query", "prompt": "document"}, enc(D + "a doc")),
                 ({"input": "a doc", "model": "embeddinggemma-2-query", "prompt": "none"}, enc("a doc")),
                 # already prefixed (qmd's own formatting): no second prompt, from any source
                 ({"input": Q + "q", "model": "embeddinggemma-2-query"}, enc(Q + "q")),
                 ({"input": "title: notes | text: body", "model": "embeddinggemma-2-document"}, enc("title: notes | text: body")),
                 ({"input": "title: notes | text: body", "prompt": "document"}, enc("title: notes | text: body")),
                 # a query-prefixed text sent as a document is left alone too (the rule is "any EG prefix")
                 ({"input": Q + "q", "prompt": "document"}, enc(Q + "q"))]
        for body, want in cases:
            st, out = self.req("POST", "/v1/embeddings", body)
            self.assertEqual(st, 200, out)
            self.assertEqual(self.ids_of_last(), want, body)
            self.assertEqual(json.loads(out)["model"], body.get("model", "stub"))
        old = getattr(self.H.cfg, "default_prompt", None)
        try:
            self.H.cfg.default_prompt = "document"
            self.assertEqual(self.req("POST", "/v1/embeddings", {"input": "a doc"})[0], 200)
            self.assertEqual(self.ids_of_last(), enc(D + "a doc"))
            self.assertEqual(self.req("POST", "/v1/embeddings", {"input": "q", "model": "embeddinggemma-2-query"})[0], 200)
            self.assertEqual(self.ids_of_last(), enc(Q + "q"))
            self.H.cfg.prefix_guard = False   # --no-prefix-guard: the old behaviour, a second prompt is added
            self.assertEqual(self.req("POST", "/v1/embeddings", {"input": D + "x"})[0], 200)
            self.assertEqual(self.ids_of_last(), enc(D + D + "x"))
        finally:
            self.H.cfg.default_prompt = old; self.H.cfg.prefix_guard = True

    def test_prompt_guard_only_looks_at_a_leading_text_part(self):
        img = b64(png())
        st, out = self.req("POST", "/v1/embeddings", {"input": {"image": img, "text": "title: x | text: y"}, "prompt": "document"})
        self.assertEqual(st, 200, out)
        ids = self.ids_of_last()
        self.assertEqual(ids[:len(self.H.tk.encode("title: none | text: ").ids) - 2],
                         self.H.tk.encode("title: none | text: ").ids[:-2])   # the image comes first: the prompt is added

    def test_truncate_option(self):
        long = "word " * 1200   # over the stub's largest bucket (1024; the unmarked 2048 is skipped)
        st, body = self.req("POST", "/v1/embeddings", {"input": long})
        self.assertEqual(st, 400); self.assertIn("truncate", body)
        st, body = self.req("POST", "/v1/embeddings", {"input": ["short", long], "truncate": True})
        self.assertEqual(st, 200, body)
        full = self.H.tk.encode(long).ids
        ids = self.ids_of_last()   # the long item is sorted last
        self.assertEqual(len(ids), 1024); self.assertEqual(ids[:-1], full[:1023]); self.assertEqual(ids[-1], full[-1])
        self.assertEqual(json.loads(body)["usage"]["prompt_tokens"], len(self.H.tk.encode("short").ids) + 1024)
        st, body = self.req("POST", "/v1/embeddings", {"input": {"text": long, "image": b64(png())}, "truncate": True})
        self.assertEqual(st, 400); self.assertIn("text-only", body)
        st, body = self.req("POST", "/v1/embeddings", {"input": "x", "truncate": "yes"})
        self.assertEqual(st, 400); self.assertIn("truncate", body)
        st, body = self.req("POST", "/v1/embeddings", {"input": "x", "truncate": None})   # JSON null = the default (false)
        self.assertEqual(st, 200, body)
        st, body = self.req("POST", "/v1/embeddings", {"input": long, "truncate": None})
        self.assertEqual(st, 400); self.assertIn("truncate", body)
        st, out = self.multipart([(b'Content-Disposition: form-data; name="input"\r\n\r\n', long.encode()),
                                  (b'Content-Disposition: form-data; name="truncate"\r\n\r\n', b"true")])
        self.assertEqual(st, 200, out)

    def test_models_lists_the_prompt_aliases(self):
        st, body = self.req("GET", "/v1/models")
        d = {m["id"]: m for m in json.loads(body)["data"]}
        self.assertEqual(set(d), {"stub", "embeddinggemma-2-query", "embeddinggemma-2-document"})
        self.assertEqual((d["stub"]["prompt"], d["embeddinggemma-2-query"]["prompt"], d["embeddinggemma-2-document"]["prompt"]),
                         ("none", "query", "document"))

    def test_models_lists_an_alias_model_name_with_its_prompt(self):
        old = self.H.cfg.model_name
        try:
            self.H.cfg.model_name = "embeddinggemma-2-query"   # --model-name set to an alias: listed once, with "query"
            st, body = self.req("GET", "/v1/models")
            data = json.loads(body)["data"]
            self.assertEqual(sorted(m["id"] for m in data), ["embeddinggemma-2-document", "embeddinggemma-2-query"])
            self.assertEqual({m["id"]: m["prompt"] for m in data}["embeddinggemma-2-query"], "query")
            st, out = self.req("POST", "/v1/embeddings", {"input": "q"})   # and a plain request gets that prompt
            self.assertEqual(st, 200, out)
            self.assertEqual(self.ids_of_last(), self.H.tk.encode(A.PROMPTS["query"] + "q").ids)
        finally:
            self.H.cfg.model_name = old

    def test_health_models_and_404(self):
        st, body = self.req("GET", "/health")
        self.assertEqual(st, 200); self.assertIn("vision", json.loads(body))
        self.assertNotIn(2048, json.loads(body)["buckets"])     # the unmarked (old-form) 2048 bucket is never served
        self.assertEqual(json.loads(body)["skipped_buckets"], [2048])
        st, body = self.req("GET", "/v1/models"); self.assertIn("image", body)
        self.assertEqual(self.req("GET", "/secret-probe-path-123")[0], 404)
        st, m = self.req("GET", "/metrics"); self.assertNotIn("probe", m)


if __name__ == "__main__":
    unittest.main(verbosity=2)
