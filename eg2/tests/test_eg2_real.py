"""Real-model tests for server/eg2_server.py: the actual text buckets + vision package over HTTP, vs references.

    EG2_REAL=1 bench/lock.sh ../venv/bin/python -m unittest tests.test_eg2_real -v      (from eg2/; uses the ANE)

Needs pkg/c/eg2-*.mlmodelc, the vision packages (vision/build_vision.sh), weights/ (bench/prepare_weights.py), the test
images (vision/make_images.py), results/vision-ref/ (vision/ref_mm.py) and results/router-NE.fid.vec.npy + tokens.json
(bench/run_rest.sh, bench/ref_st.py). Vision = the 4-stage chain pkg/v/eg2-vision-2520-s{0-4,..,12-16} unless
EG2_VISION_MODEL is set (e.g. pkg/v/eg2-vision-2520.mlmodelc); EG2_VISION_CU=gpu runs it on the GPU.
Without EG2_REAL=1, or with any of those files missing, every test is skipped.
"""
import base64, http.client, json, os, sys, threading, time, unittest
from types import SimpleNamespace
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "server")); sys.path.insert(0, os.path.join(ROOT, "vision"))
import eg2_server as A  # noqa: E402
import cases as K  # noqa: E402

REAL = os.environ.get("EG2_REAL") == "1"
REF = os.path.join(ROOT, "results", "vision-ref")
TARGET = 0.9998
NEEDED = [os.path.join(ROOT, "pkg", "c"), os.path.join(ROOT, "weights", "tokenizer.json"), os.path.join(ROOT, "weights", "embed_f16.npy"),
          os.path.join(ROOT, "weights", "vision_pos_f32.npy"), os.path.join(REF, "meta.json"), os.path.join(K.DATA, "manifest.json"),
          os.path.join(ROOT, "results", "tokens.json"), os.path.join(ROOT, "results", "router-NE.fid.vec.npy")]
MISSING = [p for p in NEEDED if not os.path.exists(p)]


def b64file(f):
    return base64.b64encode(open(os.path.join(K.DATA, f), "rb").read()).decode()


@unittest.skipUnless(REAL, "set EG2_REAL=1 (uses the ANE; run under bench/lock.sh)")
@unittest.skipIf(REAL and MISSING, f"missing: {', '.join(os.path.relpath(p, ROOT) for p in MISSING)}")
class TestReal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer
        W = os.path.join(ROOT, "weights")
        cls.adm = A.Admission(64)
        cls.t = A.TextWorker(os.path.join(ROOT, "pkg", "c"), os.path.join(W, "embed_f16.npy"), 8, 4, cls.adm)
        vm = os.environ.get("EG2_VISION_MODEL") or ",".join(os.path.join(ROOT, "pkg", "v", f"eg2-vision-2520-s{a}-{a + 4}.mlmodelc") for a in (0, 4, 8, 12))
        cls.v = A.VisionWorker(vm, os.path.join(W, "vision_pos_f32.npy"),
                               os.environ.get("EG2_VISION_CU", "ane"), 0, cls.t, cls.adm)
        cfg = SimpleNamespace(log_requests=False, max_body_bytes=64 << 20, max_inputs=2048, max_images=64, max_images_per_input=8,
                              resize="torch", model_name="eg2", started=time.time(), max_queue=64)

        class H(A.Handler):
            pass
        H.cfg, H.text, H.vision, H.adm, H.tk, H.metrics = cfg, cls.t, cls.v, cls.adm, Tokenizer.from_file(os.path.join(W, "tokenizer.json")), A.Metrics()
        cls.httpd = A.Server(("127.0.0.1", 0), H); cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        t0 = time.time(); cls.t.start(); cls.v.start()
        assert cls.t.ready.wait(900), "text buckets did not load"
        print(f"\n  text buckets loaded in {time.time() - t0:.1f} s: {cls.t.buckets}", flush=True)
        cls.meta = json.load(open(os.path.join(REF, "meta.json")))

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown(); cls.v.stop(); cls.v.join(30); cls.t.stop(); cls.t.join(30)

    def post(self, body, headers=None, raw=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=600)
        try:
            c.request("POST", "/v1/embeddings", raw if raw is not None else json.dumps(body), headers or {"Content-Type": "application/json"})
            r = c.getresponse(); out = r.read()
            self.assertEqual(r.status, 200, out[:300])
            return np.array([d["embedding"] for d in json.loads(out)["data"]], np.float64)
        finally:
            c.close()

    def ref(self, name):
        return np.load(os.path.join(REF, self.meta[name]["file"]))["vec"].astype(np.float64)

    def test_1_text_unchanged(self):
        TJ = json.load(open(os.path.join(ROOT, "results", "tokens.json")))
        RNE = np.load(os.path.join(ROOT, "results", "router-NE.fid.vec.npy")).astype(np.float64)
        RNE /= np.linalg.norm(RNE, axis=1, keepdims=True)
        V = self.post({"input": TJ["fid"]})
        c = (V * RNE).sum(1)
        print(f"\n  text fid (60) vs the text build's router vectors: min cos {c.min():.9f}")
        self.assertGreater(c.min(), 0.9999999)
        self.assertEqual(self.v.loads, 0)   # text never loads the vision model

    def test_2_images_document_prompt(self):
        files = K.images()
        V = self.post({"input": [{"image": b64file(f)} for f in files], "prompt": "document"})
        c = np.array([v @ self.ref(f"imgdoc:{f}") for v, f in zip(V, files)])
        print(f"\n  {len(files)} images (document prompt) vs ST fp32: min {c.min():.6f} mean {c.mean():.6f}")
        self.assertGreater(c.min(), TARGET)
        V2 = self.post({"input": [{"image": b64file(f)} for f in files[:4]]})
        c2 = np.array([v @ self.ref(f"img:{f}") for v, f in zip(V2, files[:4])])
        self.assertGreater(c2.min(), TARGET)

    def test_3_mixed(self):
        cs = []
        for name, parts, prompt in K.cases():
            if not name.startswith("mix:"):
                continue
            content = [{"type": "text", "text": v} if k == "text" else {"type": "image", "image": b64file(v)} for k, v in parts]
            v = self.post({"input": [content], "prompt": prompt})[0]
            cs.append(v @ self.ref(name))
        print(f"\n  {len(cs)} mixed inputs vs ST fp32: min {min(cs):.6f}")
        self.assertGreater(min(cs), TARGET)
        # dict shorthand keeps key order (as ST's dict input)
        v = self.post({"input": {"text": "Revenue by quarter for 2025.", "image": b64file("chart_bar.png")}, "prompt": "document"})[0]
        self.assertGreater(v @ self.ref("mix:text+img:chart_bar.png"), TARGET)

    def test_4_multipart_equals_json(self):
        bnd = "eg2bNdry"
        f = "sk_flower.jpg" if "sk_flower.jpg" in K.images() else "scene_hills.png"   # a JPEG when scikit-learn made one
        ctype = "image/jpeg" if f.endswith(".jpg") else "image/png"
        data = open(os.path.join(K.DATA, f), "rb").read()
        body = (f"--{bnd}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{f}\"\r\nContent-Type: {ctype}\r\n\r\n").encode() + data + \
               f"\r\n--{bnd}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\ndocument\r\n--{bnd}--\r\n".encode()
        v1 = self.post(None, {"Content-Type": f"multipart/form-data; boundary={bnd}"}, body)[0]
        v2 = self.post({"input": {"image": b64file(f)}, "prompt": "document"})[0]
        self.assertGreater(v1 @ v2, 0.9999999)
        self.assertGreater(v1 @ self.ref(f"imgdoc:{f}"), TARGET)

    def test_5_health(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("GET", "/health"); h = json.loads(c.getresponse().read()); c.close()
        self.assertEqual(h["status"], "ok"); self.assertEqual(h["vision"]["state"], "ready")
        # every served bucket carries the mqa-fold build marker (2048 included, when built)
        for S in h["buckets"]:
            self.assertTrue(A.marker_ok(A.bucket_marker(os.path.join(ROOT, "pkg", "c", f"eg2-{S}.mlmodelc"))), S)
        self.assertEqual(h["skipped_buckets"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
