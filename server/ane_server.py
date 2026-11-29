"""OpenAI-compatible /v1/embeddings server for the ANE EmbeddingGemma-300M buckets.

    python server/ane_server.py --models pkg/c --tokenizer PATH/TO/tokenizer.json [--port 8095] [--truncate]

Endpoints: POST /v1/embeddings (also /embeddings), GET /v1/models, GET /health, GET /metrics.

- No prompt prefixes are added. Send the EmbeddingGemma prompts yourself, as with llama-server:
  queries "task: search result | query: <text>", documents "title: <title or none> | text: <text>".
- An input longer than the largest bucket is a 400 error naming its length, unless --truncate is given.
- One worker thread owns every Core ML model and is the only thread that calls predict(). HTTP threads
  tokenise, validate and queue; the worker runs each request's inputs sorted by length (so it walks the
  buckets in order), a slice at a time, round-robin across active requests, picking up new arrivals before
  every slice: a query waits at most one slice per other active request.
- --max-queue bounds requests queued or running (503 beyond it). SIGTERM/SIGINT drains: new requests get 503,
  accepted ones finish (up to --drain-s), then the process exits.

Standard library plus numpy, coremltools and tokenizers (the versions in requirements.txt).
"""
import argparse, base64, collections, faulthandler, glob, json, logging, os, queue, re, resource, signal, socket, socketserver, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

faulthandler.enable()  # a native crash still leaves a Python traceback in the log
log = logging.getLogger("ane_server")

MRL_DIMS = (768, 512, 256, 128)  # EmbeddingGemma's Matryoshka sizes
LAT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)


class ShuttingDown(Exception):
    pass


class Job:
    __slots__ = ("ids", "order", "pos", "out", "done", "error", "t_queued", "t_start", "padded")

    def __init__(self, ids):
        self.ids = ids
        self.order = sorted(range(len(ids)), key=lambda i: len(ids[i]))  # shortest first: buckets in order
        self.pos = 0
        self.out = np.empty((len(ids), 768), np.float32)
        self.done = threading.Event()
        self.error = None
        self.t_queued = time.perf_counter()
        self.t_start = None
        self.padded = 0


class ModelWorker(threading.Thread):
    """Owns the Core ML models. Loads, warms and predicts on this one thread only."""

    def __init__(self, model_dir, slice_n, max_queue):
        super().__init__(name="ane-worker", daemon=True)
        self.model_dir, self.slice_n = model_dir, slice_n
        self.q = queue.Queue()  # admission is bounded by `slots`, not by this queue
        self.slots = threading.BoundedSemaphore(max_queue)  # one per accepted request until it completes
        self.outstanding = 0  # accepted, not yet completed (queued or being run): ane_embed_queue_depth
        self._lock = threading.Lock()  # guards outstanding, stopping, and the order of put() vs the stop sentinel
        self.stopping = False
        self.ready = threading.Event()
        self.failed = None
        self.paths = {}
        for p in glob.glob(os.path.join(model_dir, "eg-*.mlmodelc")):
            m = re.search(r"eg-(\d+)\.mlmodelc$", p.rstrip("/"))
            if m:
                self.paths[int(m.group(1))] = p
        if not self.paths:
            raise FileNotFoundError(f"no eg-<S>.mlmodelc in {model_dir}")
        self.buckets = sorted(self.paths)
        self.max_len = self.buckets[-1]
        self.models = {}
        self.loaded = 0
        self.load_s = None
        self.predict_s = 0.0

    def run(self):
        try:
            self._load()
        except BaseException as e:  # noqa: BLE001 - reported to the main thread, which exits non-zero
            self.failed = f"{type(e).__name__}: {e}"
            log.exception("model load failed")
            return
        self._serve()

    def _load(self):
        # coremltools imports torch and transformers when they are installed (they are, in a venv built from
        # requirements.txt): ~0.2 GB RSS that nothing here uses. A None entry makes the import fail, so coremltools
        # skips them.
        for mod in ("torch", "transformers"):
            sys.modules.setdefault(mod, None)
        import coremltools as ct
        cu = ct.ComputeUnit.CPU_AND_NE  # explicit: ALL routes this model to the GPU (12-15 GB RSS, no ANE)
        # Persistent per-bucket input buffers, filled in place. Core ML releases the previous input's
        # MLFeatureValue on a background queue; if that dropped the last reference to a numpy array,
        # coremltools would free it without the GIL -> SIGSEGV after idle time with several models loaded.
        self.bufs = {S: (np.zeros((1, S), np.int32), np.zeros((1, S), np.int32)) for S in self.buckets}
        t_all = time.perf_counter()
        for S in self.buckets:
            t0 = time.perf_counter()
            self.models[S] = ct.models.CompiledMLModel(self.paths[S], compute_units=cu)
            t1 = time.perf_counter()
            x, am = self.bufs[S]
            x[:] = 100; am[:] = 1  # warm once at full length (first predict pays one-off setup)
            self.models[S].predict({"input_ids": x, "attention_mask": am})
            t2 = time.perf_counter()
            self.loaded += 1
            log.info("bucket %d: load %.2f s, warm predict %.1f ms", S, t1 - t0, (t2 - t1) * 1000)
        self.load_s = time.perf_counter() - t_all
        log.info("ready: %d buckets %s in %.1f s (CPU_AND_NE); first load after install or cache eviction compiles "
                 "for the ANE (about 2 min for 10 buckets), a cached reload is under a few seconds", len(self.buckets),
                 self.buckets, self.load_s)
        self.ready.set()

    def _predict(self, ids):
        n = len(ids)
        S = next(b for b in self.buckets if b >= n)  # lengths are checked before queueing
        x, am = self.bufs[S]
        x[:] = 0; am[:] = 0; x[0, :n] = ids; am[0, :n] = 1
        v = np.array(self.models[S].predict({"input_ids": x, "attention_mask": am})["embedding"][0], np.float32)
        return v / np.linalg.norm(v), S  # the in-graph L2 norm runs in fp16; renormalise in fp32

    def _step(self, job):
        if job.t_start is None:
            job.t_start = time.perf_counter()
        t0 = time.perf_counter()
        try:
            for _ in range(self.slice_n):
                if job.pos >= len(job.order):
                    break
                i = job.order[job.pos]
                job.out[i], S = self._predict(job.ids[i])
                job.padded += S
                job.pos += 1
        except Exception as e:  # noqa: BLE001 - becomes a 500 for this request only
            log.exception("predict failed")
            job.error = f"{type(e).__name__}: {e}"
        self.predict_s += time.perf_counter() - t0
        return job.error is not None or job.pos >= len(job.order)

    def _take(self, item, active):
        if item is None:  # the stop sentinel: every accepted job was queued before it
            self._stop_seen = True
        else:
            active.append(item)

    def _drain_q(self, active):
        while True:  # take in everything that has arrived, so it gets a turn before the current job's next slice
            try:
                self._take(self.q.get_nowait(), active)
            except queue.Empty:
                return

    def _finish(self, job):
        job.done.set()
        with self._lock:
            self.outstanding -= 1
        self.slots.release()

    def _serve(self):
        active = collections.deque()
        self._stop_seen = False
        while True:
            if not active:
                if self._stop_seen:
                    return  # stopping, and every accepted request has completed
                self._take(self.q.get(), active)
            self._drain_q(active)
            if not active:
                continue
            job = active.popleft()
            if self._step(job):
                self._finish(job)
            else:
                self._drain_q(active)  # a query that arrived during this slice runs before the next one
                active.append(job)

    def submit(self, ids):
        """Queue a request. Raises queue.Full when --max-queue requests are outstanding, ShuttingDown when stopping."""
        job = Job(ids)  # allocate before taking a permit, so a failure here can't leak one
        with self._lock:
            if self.stopping:
                raise ShuttingDown()
            if not self.slots.acquire(blocking=False):
                raise queue.Full()
            self.outstanding += 1
            self.q.put(job)
        return job

    def stop(self):
        """Refuse new requests; the worker finishes every accepted one, then exits."""
        with self._lock:
            if not self.stopping:
                self.stopping = True
                self.q.put(None)


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = collections.Counter()   # (path, status) -> n
        self.inputs = self.tokens = self.padded = self.truncated = 0
        self.lat_sum = self.wait_sum = 0.0
        self.lat_count = 0
        self.lat_hist = [0] * len(LAT_BUCKETS)
        self.inflight = 0  # accepted embedding requests whose response is not yet sent

    def enter(self, d):
        with self.lock:
            self.inflight += d

    def request(self, path, status):
        with self.lock:
            self.requests[(path, status)] += 1

    def embed(self, n_inputs, tokens, padded, truncated, latency, wait):
        with self.lock:
            self.inputs += n_inputs; self.tokens += tokens; self.padded += padded; self.truncated += truncated
            self.lat_sum += latency; self.wait_sum += wait; self.lat_count += 1
            for k, b in enumerate(LAT_BUCKETS):
                if latency <= b:
                    self.lat_hist[k] += 1


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive: no TCP setup per request
    server_version = "embeddinggemma-ane"
    timeout = 300  # idle keep-alive connections are closed after this

    # set on the class by main()
    cfg = worker = tk = tk_trunc = metrics = None

    def setup(self):
        super().setup()
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # headers and body go as separate writes

    def log_message(self, fmt, *args):
        if self.cfg.log_requests:
            log.info("%s %s", self.address_string(), fmt % args)

    def _send(self, status, obj, path, ctype="application/json"):
        body = obj if isinstance(obj, bytes) else json.dumps(obj, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.metrics.request(path, status)

    def _error(self, status, message, path, param=None, etype="invalid_request_error"):
        self._send(status, {"error": {"message": message, "type": etype, "param": param, "code": None}}, path)

    def do_GET(self):
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path == "/health":
            w = self.worker
            if w.ready.is_set():
                self._send(200, {"status": "ok", "buckets": w.buckets, "max_tokens": w.max_len, "load_s": round(w.load_s, 2)}, path)
            else:
                self._send(503, {"status": "loading", "loaded": w.loaded, "buckets": len(w.buckets)}, path)
        elif path in ("/v1/models", "/models"):
            self._send(200, {"object": "list", "data": [{
                "id": self.cfg.model_name, "object": "model", "created": int(self.cfg.started), "owned_by": "local",
                "max_tokens": self.worker.max_len, "dimensions": list(MRL_DIMS), "buckets": self.worker.buckets,
                "truncate": self.cfg.truncate}]}, "/v1/models")
        elif path == "/metrics":
            self._send(200, self._metrics_text().encode(), path, "text/plain; version=0.0.4")
        else:
            self._error(404, f"no route for GET {path}", "other")  # metrics label: never the raw client path

    def do_POST(self):
        path = self.path.split("?", 1)[0].rstrip("/")
        if path not in ("/v1/embeddings", "/embeddings"):
            self._drain()
            return self._error(404, f"no route for POST {path}", "other")
        path = "/v1/embeddings"
        t0 = time.perf_counter()
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            self.close_connection = True
            return self._error(411, "chunked bodies are not supported; send Content-Length", path)
        try:
            length = int(self.headers.get("Content-Length") or "")
        except ValueError:
            self.close_connection = True
            return self._error(411, "Content-Length is required", path)
        if length < 0:
            self.close_connection = True
            return self._error(400, f"Content-Length is negative ({length})", path)
        if length > self.cfg.max_body_bytes:
            self.close_connection = True
            return self._error(413, f"body is {length} bytes; the limit is {self.cfg.max_body_bytes}", path)
        try:
            req = json.loads(self.rfile.read(length))
        except (ValueError, UnicodeDecodeError) as e:
            return self._error(400, f"body is not valid JSON: {e}", path)
        if not isinstance(req, dict):
            return self._error(400, "body must be a JSON object", path)
        if not self.worker.ready.is_set():
            return self._error(503, f"loading models ({self.worker.loaded}/{len(self.worker.buckets)}); poll GET /health",
                               path, etype="server_error")

        texts = req.get("input")
        if isinstance(texts, str):
            texts = [texts]
        if not isinstance(texts, list) or not texts:
            return self._error(400, "'input' must be a non-empty string or a non-empty list of strings", path, "input")
        if not all(isinstance(t, str) for t in texts):
            return self._error(400, "'input' must contain strings only (token-id input is not supported)", path, "input")
        if len(texts) > self.cfg.max_inputs:
            return self._error(400, f"'input' has {len(texts)} items; the limit is {self.cfg.max_inputs}", path, "input")
        for i, t in enumerate(texts):
            if not t:
                return self._error(400, f"input[{i}] is an empty string", path, "input")
        fmt = req.get("encoding_format") or "float"
        if fmt not in ("float", "base64"):
            return self._error(400, f"'encoding_format' must be 'float' or 'base64', not {fmt!r}", path, "encoding_format")
        dims = req.get("dimensions")
        if dims is not None and (type(dims) is not int or dims not in MRL_DIMS):
            return self._error(400, f"'dimensions' must be one of {list(MRL_DIMS)} (EmbeddingGemma Matryoshka sizes)", path, "dimensions")
        model = req.get("model")
        model = model if isinstance(model, str) and model else self.cfg.model_name

        ids = [e.ids for e in self.tk.encode_batch(texts)]
        mx, n_trunc = self.worker.max_len, 0
        long_ = [i for i, x in enumerate(ids) if len(x) > mx]
        if long_:
            if not self.cfg.truncate:
                i = long_[0]
                more = f" ({len(long_)} inputs are too long)" if len(long_) > 1 else ""
                return self._error(400, f"input[{i}] is {len(ids[i])} tokens; the maximum is {mx} (the largest bucket){more}. "
                                   "Split it, or start the server with --truncate", path, "input")
            for i, e in zip(long_, self.tk_trunc.encode_batch([texts[i] for i in long_])):
                ids[i] = e.ids  # HF-style truncation: <bos> + first tokens + <eos>
            n_trunc = len(long_)

        self.metrics.enter(1)  # counted before submit, so a shutdown drain cannot miss an accepted request
        try:
            try:
                job = self.worker.submit(ids)
            except queue.Full:
                return self._error(503, f"{self.cfg.max_queue} requests are already queued or running (--max-queue); "
                                   "retry later", path, etype="server_error")
            except ShuttingDown:
                self.close_connection = True
                return self._error(503, "the server is shutting down", path, etype="server_error")
            self._reply(job, ids, dims, fmt, model, n_trunc, path, t0)
        finally:
            self.metrics.enter(-1)

    def _reply(self, job, ids, dims, fmt, model, n_trunc, path, t0):
        job.done.wait()
        if job.error:
            return self._error(500, f"inference failed: {job.error}", path, etype="server_error")
        V = job.out
        if dims is not None and dims != V.shape[1]:
            V = V[:, :dims]
            V = V / np.linalg.norm(V, axis=1, keepdims=True)
        if fmt == "base64":
            data = [{"object": "embedding", "index": i, "embedding": base64.b64encode(v.astype("<f4").tobytes()).decode()}
                    for i, v in enumerate(V)]
        else:
            data = [{"object": "embedding", "index": i, "embedding": v.tolist()} for i, v in enumerate(V)]
        ntok = sum(len(x) for x in ids)
        self._send(200, {"object": "list", "data": data, "model": model,
                         "usage": {"prompt_tokens": ntok, "total_tokens": ntok}}, path)
        self.metrics.embed(len(ids), ntok, job.padded, n_trunc, time.perf_counter() - t0, job.t_start - job.t_queued)

    def _drain(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if 0 < n <= self.cfg.max_body_bytes:
                self.rfile.read(n)
            elif n:
                self.close_connection = True
        except ValueError:
            self.close_connection = True

    def _metrics_text(self):
        m, w = self.metrics, self.worker
        with m.lock:
            L = ["# TYPE ane_embed_requests_total counter"]
            L += [f'ane_embed_requests_total{{path="{p}",status="{s}"}} {n}' for (p, s), n in sorted(m.requests.items())]
            L += ["# TYPE ane_embed_inputs_total counter", f"ane_embed_inputs_total {m.inputs}",
                  "# TYPE ane_embed_tokens_total counter", f"ane_embed_tokens_total {m.tokens}",
                  "# TYPE ane_embed_padded_tokens_total counter", f"ane_embed_padded_tokens_total {m.padded}",
                  "# TYPE ane_embed_truncated_inputs_total counter", f"ane_embed_truncated_inputs_total {m.truncated}",
                  "# TYPE ane_embed_request_seconds histogram"]
            for b, c in zip(LAT_BUCKETS, m.lat_hist):  # already cumulative (Metrics.embed)
                L.append(f'ane_embed_request_seconds_bucket{{le="{b}"}} {c}')
            L += [f'ane_embed_request_seconds_bucket{{le="+Inf"}} {m.lat_count}',
                  f"ane_embed_request_seconds_sum {m.lat_sum:.6f}", f"ane_embed_request_seconds_count {m.lat_count}",
                  "# TYPE ane_embed_queue_wait_seconds_sum counter", f"ane_embed_queue_wait_seconds_sum {m.wait_sum:.6f}"]
        L += ["# TYPE ane_embed_predict_seconds_sum counter", f"ane_embed_predict_seconds_sum {w.predict_s:.6f}",
              "# TYPE ane_embed_queue_depth gauge", f"ane_embed_queue_depth {w.outstanding}",
              "# TYPE ane_embed_ready gauge", f"ane_embed_ready {int(w.ready.is_set())}",
              "# TYPE ane_embed_load_seconds gauge", f"ane_embed_load_seconds {w.load_s or 0:.3f}",
              "# TYPE process_max_rss_bytes gauge",
              f"process_max_rss_bytes {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)}"]
        return "\n".join(L) + "\n"


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128  # listen() backlog; the default of 5 refuses bursts of new connections

    def server_bind(self):
        # HTTPServer.server_bind calls socket.getfqdn(host), a reverse DNS lookup that took 35 s on one test
        # machine. The name is only used for CGI variables; skip the lookup.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", default="pkg/c", help="directory of eg-<S>.mlmodelc buckets (default: pkg/c)")
    ap.add_argument("--tokenizer", required=True, help="the model's tokenizer.json (unsloth/embeddinggemma-300m)")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8095, help="port (default: 8095)")
    ap.add_argument("--model-name", default="embeddinggemma-300m-ane",
                    help="id for /v1/models and responses that send no 'model' (a request's own 'model' is echoed)")
    ap.add_argument("--truncate", action="store_true",
                    help="truncate inputs over the largest bucket instead of returning 400")
    ap.add_argument("--slice", type=int, default=8, help="inputs the worker runs from one request before serving the next queued one (default: 8)")
    ap.add_argument("--max-inputs", type=int, default=2048, help="max strings per request (default: 2048)")
    ap.add_argument("--max-body-mb", type=float, default=32, help="max request body in MiB (default: 32)")
    ap.add_argument("--max-queue", type=int, default=256,
                    help="max requests queued or running at once; more get 503 (default: 256)")
    ap.add_argument("--drain-s", type=float, default=30,
                    help="on SIGTERM/SIGINT, seconds to finish accepted requests before exiting (default: 30)")
    ap.add_argument("--log-requests", action="store_true", help="log every HTTP request")
    cfg = ap.parse_args(argv)
    cfg.max_body_bytes = int(cfg.max_body_mb * 1024 * 1024)
    cfg.started = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)

    from tokenizers import Tokenizer
    worker = ModelWorker(cfg.models, max(1, cfg.slice), cfg.max_queue)
    tk = Tokenizer.from_file(cfg.tokenizer)
    tk_trunc = None
    if cfg.truncate:
        tk_trunc = Tokenizer.from_file(cfg.tokenizer)
        tk_trunc.enable_truncation(worker.max_len)
    Handler.cfg, Handler.worker, Handler.tk, Handler.tk_trunc, Handler.metrics = cfg, worker, tk, tk_trunc, Metrics()

    httpd = Server((cfg.host, cfg.port), Handler)  # bind before the slow load: fail fast on a busy port
    log.info("listening on http://%s:%d (pid %d); loading %d buckets from %s; truncate=%s; no prompt prefixes are added",
             cfg.host, cfg.port, os.getpid(), len(worker.buckets), cfg.models, cfg.truncate)
    stop = threading.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.set())
    threading.Thread(target=httpd.serve_forever, name="http", daemon=True).start()
    worker.start()
    while not stop.wait(0.5):
        if worker.failed or not worker.is_alive():
            log.error("worker stopped: %s", worker.failed or "exited")
            httpd.shutdown()
            return 1
    if not worker.ready.is_set():
        log.info("shutting down while loading models")
        httpd.shutdown()
        return 0
    # Drain: refuse new requests (503), let the worker finish every accepted one, let their handlers reply.
    log.info("shutting down: finishing %d accepted requests (up to %d s)", worker.outstanding, cfg.drain_s)
    t_end = time.monotonic() + cfg.drain_s
    worker.stop()
    worker.join(timeout=max(0.0, t_end - time.monotonic()))
    while Handler.metrics.inflight and time.monotonic() < t_end:
        time.sleep(0.05)
    if worker.is_alive() or Handler.metrics.inflight:
        log.warning("drain timed out: %d requests dropped", worker.outstanding)
    httpd.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
