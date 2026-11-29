"""Scheduling, admission and HTTP-edge tests for server/ane_server.py with a stubbed model (no Core ML, no ANE).

    ANE_TOKENIZER=PATH/TO/tokenizer.json venv/bin/python -m unittest tests.test_server_stub -v

The worker's _load and _predict are replaced: _predict records which request each input came from and sleeps
10 ms (or blocks on a gate). The HTTP tests need the real tokenizer (ANE_TOKENIZER); the worker tests do not.
"""
import http.client, json, os, socket, sys, tempfile, threading, time, unittest
from types import SimpleNamespace
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "server"))
import ane_server as A  # noqa: E402

TOKENIZER = os.environ.get("ANE_TOKENIZER")
PREDICT_S = 0.010


def model_dir():
    d = tempfile.mkdtemp(prefix="ane-stub-")
    for S in (64, 512, 1536):
        os.mkdir(os.path.join(d, f"eg-{S}.mlmodelc"))  # only the names are read by the stub
    return d


class StubWorker(A.ModelWorker):
    def __init__(self, slice_n=8, max_queue=256, gate=None):
        super().__init__(model_dir(), slice_n, max_queue)
        self.trace, self.gate = [], gate

    def _load(self):
        self.loaded, self.load_s = len(self.buckets), 0.0
        self.ready.set()

    def _predict(self, ids):
        if self.gate is not None:
            self.gate.wait()
        time.sleep(PREDICT_S)
        self.trace.append(ids[0])  # the first id tags the request
        return np.ones(768, np.float32) / np.sqrt(768), 64


def wait_for(cond, timeout=10):
    t0 = time.time()
    while not cond():
        if time.time() - t0 > timeout:
            raise AssertionError("timed out")
        time.sleep(0.001)


class TestFairness(unittest.TestCase):
    def setUp(self):
        self.w = StubWorker(slice_n=8)
        self.w.start()

    def tearDown(self):
        self.w.stop(); self.w.join(5)

    def test_mid_slice_query_waits_at_most_one_slice(self):
        bulk = self.w.submit([[7, 1]] * 40)
        wait_for(lambda: len(self.w.trace) >= 3)  # the worker is part-way through bulk's first slice
        n0, t0 = len(self.w.trace), time.perf_counter()
        q = self.w.submit([[9, 1]])
        q.done.wait(5)
        dt = time.perf_counter() - t0
        k = self.w.trace.index(9)
        before = k - n0  # bulk inputs run between the query's arrival and its predict
        print(f"\n  mid-slice query: {before} bulk predicts ran first (slice 8), {dt * 1000:.0f} ms at {PREDICT_S * 1000:.0f} ms/predict")
        self.assertLessEqual(before, 8)  # the rest of the current slice only, never a second slice
        bulk.done.wait(5)
        self.assertTrue(bulk.done.is_set())

    def test_one_slice_per_other_active_request(self):
        b1 = self.w.submit([[7, 1]] * 40)
        b2 = self.w.submit([[8, 1]] * 40)
        wait_for(lambda: len(self.w.trace) >= 3)
        n0 = len(self.w.trace)
        q = self.w.submit([[9, 1]])
        q.done.wait(5)
        before = self.w.trace.index(9) - n0
        print(f"\n  query behind 2 bulk requests: {before} bulk predicts ran first (at most 2 slices of 8)")
        self.assertLessEqual(before, 16)
        b1.done.wait(5); b2.done.wait(5)


class TestAdmissionAndShutdown(unittest.TestCase):
    def test_max_queue_counts_running_requests(self):
        gate = threading.Event()
        w = StubWorker(max_queue=4, gate=gate); w.start()
        jobs = [w.submit([[i, 1]] * 3) for i in range(4)]
        wait_for(lambda: w.outstanding == 4)
        with self.assertRaises(A.queue.Full):
            w.submit([[9, 1]])
        gate.set()
        for j in jobs:
            self.assertTrue(j.done.wait(5))
        wait_for(lambda: w.outstanding == 0)
        self.assertTrue(w.submit([[9, 1]]).done.wait(5))  # slots are released on completion
        w.stop(); w.join(5)

    def test_shutdown_finishes_accepted_requests(self):
        w = StubWorker(); w.start()
        a = w.submit([[7, 1]] * 20)
        b = w.submit([[8, 1]] * 5)
        wait_for(lambda: len(w.trace) >= 2)
        w.stop()
        with self.assertRaises(A.ShuttingDown):
            w.submit([[9, 1]])
        self.assertTrue(a.done.wait(5) and b.done.wait(5))
        self.assertEqual((a.pos, b.pos, a.error, b.error), (20, 5, None, None))
        w.join(5)
        self.assertFalse(w.is_alive())
        self.assertNotIn(9, w.trace)


@unittest.skipUnless(TOKENIZER, "set ANE_TOKENIZER for the HTTP stub tests")
class TestHTTPStub(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer
        cls.gate = threading.Event(); cls.gate.set()
        cls.w = StubWorker(max_queue=4, gate=cls.gate); cls.w.start()
        cfg = SimpleNamespace(log_requests=False, max_body_bytes=1 << 20, max_inputs=2048, truncate=False,
                              model_name="stub", started=time.time(), max_queue=4)

        class H(A.Handler):
            pass
        H.cfg, H.worker, H.tk, H.tk_trunc, H.metrics = cfg, cls.w, Tokenizer.from_file(TOKENIZER), None, A.Metrics()
        cls.httpd = A.Server(("127.0.0.1", 0), H)
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.gate.set(); cls.httpd.shutdown(); cls.w.stop(); cls.w.join(5)

    def req(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            c.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"})
            r = c.getresponse(); raw = r.read()
            return r.status, raw.decode()
        finally:
            c.close()

    def test_fifth_concurrent_request_gets_503(self):
        self.gate.clear()
        out = []
        th = [threading.Thread(target=lambda: out.append(self.req("POST", "/v1/embeddings", {"input": "x"})[0]))
              for _ in range(4)]
        [t.start() for t in th]
        wait_for(lambda: self.w.outstanding == 4)
        st, body = self.req("POST", "/v1/embeddings", {"input": "x"})
        self.assertEqual(st, 503)
        self.assertIn("--max-queue", body)
        st, m = self.req("GET", "/metrics")
        self.assertIn("ane_embed_queue_depth 4", m)
        self.gate.set()
        [t.join(10) for t in th]
        self.assertEqual(out, [200] * 4)
        wait_for(lambda: self.w.outstanding == 0)

    def test_negative_content_length_is_400(self):
        s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
        try:
            s.sendall(b"POST /v1/embeddings HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: -5\r\n\r\n")
            data = b""
            while True:  # the server closes the connection after the error
                chunk = s.recv(65536)
                if not chunk:
                    break
                data += chunk
        finally:
            s.close()
        self.assertTrue(data.startswith(b"HTTP/1.1 400"), data[:80])
        self.assertIn(b"negative", data)

    def test_404_metrics_label_is_not_the_raw_path(self):
        self.assertEqual(self.req("GET", "/secret-probe-path-123")[0], 404)
        self.assertEqual(self.req("POST", "/v1/other-probe-456", {"input": "x"})[0], 404)
        st, m = self.req("GET", "/metrics")
        self.assertNotIn("probe", m)
        self.assertIn('path="other",status="404"', m)


if __name__ == "__main__":
    unittest.main(verbosity=2)
