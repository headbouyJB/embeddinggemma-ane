"""OpenAI-style /v1/embeddings server for EmbeddingGemma 2 on the Apple Neural Engine: text, images, and mixed inputs.

    python server/eg2_server.py --text-models pkg/c --vision-model pkg/v/ev.mlmodelc --weights weights [--port 8096]

Endpoints: POST /v1/embeddings (also /embeddings), GET /v1/models, GET /health, GET /metrics.

Inputs ('input' is a string or a list; each item is one embedding):
- "text"                                   a text (no prompt is added unless 'prompt' is given)
- {"image": IMG}                           one image
- {"text": "...", "image": IMG}            text and image in the KEY ORDER given (as sentence-transformers' dict input)
- {"content": [PART, ...]} or [PART, ...]  any ordered mix; PART = {"type": "text", "text": "..."} |
                                           {"type": "image", "image": IMG} | {"type": "image_url", "image_url": {"url": "data:..."}}
IMG is base64 image bytes or a data: URL. URLs are NEVER fetched (http/https/file/... -> 400).
The prompt (prepended to every item, exactly as sentence-transformers' prompt=; encode_document on an image gives
"title: none | text: " + image) is chosen in this order:
  1. the request's 'prompt': "query" / "document" (the EmbeddingGemma prompts), "none" or "" (no prompt), or a literal;
  2. the model alias: 'model' "embeddinggemma-2-query" or "embeddinggemma-2-document" (listed in /v1/models);
  3. --default-prompt (query | document | none | a literal; default none, i.e. nothing is added).
Prefix guard (on unless --no-prefix-guard): an item whose text already starts with an EmbeddingGemma prefix
("task: ... | query: " or "title: ... | text: ") gets no second prompt.
Optional 'truncate': true cuts a text-only item that is over the largest bucket to that bucket (the tail is dropped,
<eos> kept) instead of the default 400. It is truncation, not splitting: the dropped text is not embedded.
multipart/form-data upload is also accepted: each file part is one image input, each part named "input" is one text
input, in body order; fields "prompt", "dimensions", "encoding_format", "model", "truncate" as in JSON.

Scheduling:
- TextWorker owns the text buckets. Its HIGH lane takes text-only requests (round-robin slices as the text server);
  its LOW lane takes the text stage of image requests and runs only when HIGH is empty, or once after every
  --low-every HIGH slices while LOW waits (no starvation).
- VisionWorker owns the vision model, loads it on the first image (lazy) and drops it after --vision-idle-s without
  image work (0 = keep). It runs one image per turn, round-robin across image requests, then hands each finished
  request to the TextWorker LOW lane. A Core ML predict cannot be interrupted, so a text query that arrives during a
  vision predict on the same ANE can still wait for that one predict (--vision-cu gpu avoids sharing the ANE).
- --max-queue bounds requests queued or running (503 beyond it). SIGTERM/SIGINT drains: new requests get 503,
  accepted ones finish (up to --drain-s), then the process exits.
"""
import argparse, base64, binascii, collections, faulthandler, gc, glob, json, logging, math, os, queue, re, resource, signal, socket, socketserver, sys, threading, time
from email.parser import BytesParser
from email.policy import HTTP as HTTP_POLICY
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eg2_mm as MM  # noqa: E402

faulthandler.enable()
log = logging.getLogger("eg2_server")

MRL_DIMS = (768, 512, 256, 128)
LAT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)
PROMPTS = {"query": "task: search result | query: ", "document": "title: none | text: ", "none": ""}
# model aliases that select a prompt (step 2 of the prompt order in the docstring)
ALIASES = {"embeddinggemma-2-query": "query", "embeddinggemma-2-document": "document"}
# the EmbeddingGemma prompt shapes from the model card: "task: <task> | query: " and "title: <title or none> | text: "
# (the space after "query:" / "text:" is optional: "query:x" and a bare trailing "query:" count as prefixed too)
EG_PREFIX_RE = re.compile(r"^(?:task: [^\n|]*\| query: ?|title: [^\n]*? \| text: ?)")
# Build marker (bench/convert.py writes it into each package's user_defined_metadata). Only buckets built with the
# exact MQA fold are served: the older repeat_interleave form is numerically wrong on the ANE at S = 2048
# (eg2/README.md, Known issues). --allow-unmarked-buckets loads unmarked buckets other than UNMARKED_NEVER, with a warning.
REQUIRED_ATTN = "mqa-fold"
MIN_CONVERTER = 2
# an unmarked bucket near 2048 is always skipped: the old form failed at 2048 in the full model and at 2016-2048 in a
# one-layer slice, so the whole window 1985..2112 (above the last correct shape built, 1984) is guarded
UNMARKED_NEVER = range(1985, 2113)
_MD_RE = re.compile(rb"\n([\x01-\x7f])(eg2\.[a-z0-9_.]+)\x12([\x00-\x7f])")


def bucket_marker(path):
    """-> the eg2.* user_defined_metadata of a compiled bucket ({} if none), read from its coremldata.bin (a protobuf;
    each entry is a map field: key string, value string) or, in an .mlpackage, from its model.mlmodel.
    Fails closed: an unreadable, truncated or unparseable file gives {} or a partial dict, which marker_ok() rejects."""
    out = {}
    for name in ("coremldata.bin", os.path.join("Data", "com.apple.CoreML", "model.mlmodel")):
        f = os.path.join(path, name)
        if not os.path.isfile(f):
            continue
        try:
            with open(f, "rb") as fh:
                b = fh.read(1 << 20)   # the metadata sits in the first few kB
        except OSError:
            return {}
        for m in _MD_RE.finditer(b):
            if m.group(1)[0] != len(m.group(2)):
                continue
            n = m.group(3)[0]; v = b[m.end():m.end() + n]
            if len(v) != n:   # truncated value
                continue
            try:
                out[m.group(2).decode()] = v.decode()
            except UnicodeDecodeError:
                pass
        break
    return out


def marker_ok(md):
    try:
        return md.get("eg2.attn") == REQUIRED_ATTN and int(md.get("eg2.converter", "0")) >= MIN_CONVERTER
    except ValueError:
        return False
URL_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


class ShuttingDown(Exception):
    pass


class BadInput(ValueError):
    def __init__(self, msg, param="input"):
        super().__init__(msg); self.param = param


class Item:
    """one embedding: token ids (filled once soft-token counts are known), images to run, soft tokens."""
    __slots__ = ("ids", "images", "softs")

    def __init__(self, ids, images=()):
        self.ids, self.images, self.softs = ids, list(images), []


class Job:
    __slots__ = ("items", "order", "pos", "out", "done", "error", "t_queued", "t_start", "padded", "img_queue",
                 "n_images", "t_vision", "status")

    def __init__(self, items):
        self.items = items
        self.order = sorted(range(len(items)), key=lambda i: len(items[i].ids))
        self.pos = 0
        self.out = np.empty((len(items), 768), np.float32)
        self.done = threading.Event()
        self.error = None
        self.t_queued = time.perf_counter(); self.t_start = None
        self.padded = 0
        self.img_queue = collections.deque((i, j) for i, it in enumerate(items) for j in range(len(it.images)))
        self.n_images = len(self.img_queue)
        self.t_vision = 0.0
        self.status = 500   # HTTP status if error is set (503 when a worker stopped)


class Admission:
    """request slots shared by both workers: a request holds one until its response is ready."""

    def __init__(self, max_queue):
        self.slots = threading.BoundedSemaphore(max_queue)
        self.lock = threading.Lock()
        self.outstanding = 0
        self.stopping = False

    def acquire(self):
        with self.lock:
            if self.stopping:
                raise ShuttingDown()
            if not self.slots.acquire(blocking=False):
                raise queue.Full()
            self.outstanding += 1

    def release(self):
        with self.lock:
            self.outstanding -= 1
        self.slots.release()


class TextWorker(threading.Thread):
    """Owns the text buckets; the only thread that calls their predict()."""

    def __init__(self, model_dir, table_path, slice_n, low_every, admission, allow_unmarked=False):
        super().__init__(name="text-worker", daemon=True)
        self.slice_n, self.low_every, self.adm = slice_n, max(1, low_every), admission
        self.q = queue.Queue()
        self.ready = threading.Event(); self.failed = None
        self.paths = {}; self.skipped = {}
        for p in sorted(glob.glob(os.path.join(model_dir, "eg2-*.mlmodelc"))):
            m = re.search(r"eg2-(\d+)\.mlmodelc$", p.rstrip("/"))
            if not m:
                continue
            S = int(m.group(1)); md = bucket_marker(p)
            if marker_ok(md):
                self.paths[S] = p
            elif allow_unmarked and not md and S not in UNMARKED_NEVER:
                log.warning("text bucket %d: no build marker (built before the MQA fold); loaded because of "
                            "--allow-unmarked-buckets. Move it out of --text-models and rebuild it with bench/build.sh", S)
                self.paths[S] = p
            else:
                why = (f"marker {md} is not eg2.attn={REQUIRED_ATTN}, eg2.converter>={MIN_CONVERTER}" if md
                       else "no build marker (built before the MQA fold)")
                self.skipped[S] = why
                log.warning("text bucket %d SKIPPED: %s; move it out of --text-models and rebuild it with bench/build.sh (%s)", S, why, p)
        if not self.paths:
            raise FileNotFoundError(f"no servable eg2-<S>.mlmodelc in {model_dir}"
                                    + (f" (skipped: {self.skipped})" if self.skipped else ""))
        self.buckets = sorted(self.paths); self.max_len = self.buckets[-1]
        self.table_path = table_path
        self.models = {}; self.loaded = 0; self.load_s = None; self.predict_s = 0.0
        self.depth = {"high": 0, "low": 0}   # updated under self.lock (read without it for /metrics)
        self.lock = threading.Lock(); self.closed = False
        self.busy = None   # multiprocessing Event shared with the vision child: set while the HIGH lane has work

    def run(self):
        try:
            self._load()
        except BaseException as e:  # noqa: BLE001
            self.failed = f"{type(e).__name__}: {e}"; log.exception("text model load failed"); return
        self._serve()

    def _load(self):
        import coremltools as ct
        self.table = np.load(self.table_path, mmap_mode="r")
        cu = ct.ComputeUnit.CPU_AND_NE
        # persistent per-bucket input buffers, filled in place (coremltools idle-free SIGSEGV workaround, see Known issues
        # in docs/embeddinggemma-300m.md)
        self.bufs = {S: (np.zeros((1, S, 512), np.float16), np.zeros((1, S), np.int32)) for S in self.buckets}
        t_all = time.perf_counter()
        for S in self.buckets:
            t0 = time.perf_counter()
            self.models[S] = ct.models.CompiledMLModel(self.paths[S], compute_units=cu)
            e, am = self.bufs[S]; e[:] = 0.01; am[:] = 1
            self.models[S].predict({"embeds": e, "attention_mask": am})
            self.loaded += 1
            log.info("text bucket %d: load+warm %.2f s", S, time.perf_counter() - t0)
        self.load_s = time.perf_counter() - t_all
        log.info("text ready: %d buckets %s in %.1f s", len(self.buckets), self.buckets, self.load_s)
        self.ready.set()

    def _predict(self, item):
        n = len(item.ids)
        S = next(b for b in self.buckets if b >= n)
        e, am = self.bufs[S]
        MM.sequence_embeds(item.ids, item.softs, self.table, e[0])
        am[:] = 0; am[0, :n] = 1
        v = np.array(self.models[S].predict({"embeds": e, "attention_mask": am})["embedding"][0], np.float32)
        return v / np.linalg.norm(v), S

    def _step(self, job):
        if job.t_start is None:
            job.t_start = time.perf_counter()
        t0 = time.perf_counter()
        try:
            for _ in range(self.slice_n):
                if job.pos >= len(job.order):
                    break
                i = job.order[job.pos]
                job.out[i], S = self._predict(job.items[i])
                job.padded += S; job.pos += 1
        except Exception as e:  # noqa: BLE001
            log.exception("text predict failed"); job.error = f"{type(e).__name__}: {e}"
        self.predict_s += time.perf_counter() - t0
        return job.error is not None or job.pos >= len(job.order)

    def _finish(self, job, lane):
        with self.lock:
            self.depth[lane] -= 1
        job.done.set()
        self.adm.release()

    def _serve(self):
        lanes = {"high": collections.deque(), "low": collections.deque()}
        stop_seen, since_low = False, 0

        def take(item):
            nonlocal stop_seen
            if item is None:
                stop_seen = True
            else:
                lanes[item[0]].append(item[1])

        def drain():
            while True:
                try:
                    take(self.q.get_nowait())
                except queue.Empty:
                    return
        while True:
            if not lanes["high"] and not lanes["low"]:
                if stop_seen:
                    return
                take(self.q.get())
            drain()
            if lanes["high"] and not (lanes["low"] and since_low >= self.low_every):
                lane = "high"; since_low += 1
            elif lanes["low"]:
                lane = "low"; since_low = 0
            else:
                continue
            job = lanes[lane].popleft()
            if self._step(job):
                self._finish(job, lane)
            else:
                drain()
                lanes[lane].append(job)
            if self.busy is not None and not lanes["high"] and self.q.empty():
                # Not atomic with submit(): a submit between the empty() check and clear() can lose its set(). The
                # gate is only a priority hint for the vision child, so the only effect is one missed hint.
                self.busy.clear()

    def submit(self, job, lane):
        """queue a job; raises ShuttingDown once stop() has been called (the job would never run)."""
        with self.lock:
            if self.closed:
                raise ShuttingDown()
            self.depth[lane] += 1
            self.q.put((lane, job))
        if lane == "high" and self.busy is not None:
            self.busy.set()

    def stop(self):
        with self.lock:
            self.closed = True
            self.q.put(None)


class VisionWorker(threading.Thread):
    """Owns the vision model (lazy load, optional idle unload); one image per turn, round-robin across requests."""

    def __init__(self, model_path, pos_path, cu, idle_s, text, admission, yield_max_s=2.0):
        super().__init__(name="vision-worker", daemon=True)
        self.model_path, self.pos_path, self.cu_name, self.idle_s, self.text, self.adm = model_path, pos_path, cu, idle_s, text, admission
        self.q = queue.Queue()
        self.model = None; self.state = "unloaded"; self.loads = 0; self.unloads = 0; self.last_load_s = None
        self.predict_s = 0.0; self.images = 0; self.depth = 0; self.pid = None; self.yield_max_s = yield_max_s
        self.lock = threading.Lock(); self.closed = False; self.failed = None
        self.active = collections.deque(); self.current = None
        if text is not None and len(MM.vision_paths(model_path or "")) > 1:
            import multiprocessing as mp
            text.busy = mp.get_context("spawn").Event()

    def _load(self):
        # the model lives in a child process: coremltools' predict() holds the GIL for the whole call (vision_proc.py)
        import vision_proc
        self.state = "loading"; t0 = time.perf_counter()
        try:
            self.model = vision_proc.VisionProcess(self.model_path, self.pos_path, self.cu_name, self.text.busy, self.yield_max_s)
        except BaseException:
            self.state = "failed"; raise
        self.pid = self.model.proc.pid
        self.last_load_s = time.perf_counter() - t0; self.loads += 1; self.state = "ready"
        log.info("vision model loaded (%s, child pid %d) in %.1f s (model load %.1f s)", self.cu_name, self.pid,
                 self.last_load_s, self.model.load_s)

    def _unload(self, why="idle"):
        if self.model is not None:
            self.model.close()
        self.model = None; gc.collect(); self.state = "unloaded"; self.unloads += 1; self.pid = None
        log.info("vision model unloaded (%s)", why)

    def _predict(self, a, Hp, Wp):
        try:
            return self.model.predict(a, Hp, Wp)
        except (EOFError, OSError, TimeoutError) as e:   # the child died or hung: drop it, reload on the next image
            log.error("vision child failed (%s); it will be restarted", e)
            self._unload("child failed")
            raise

    def _run_one(self, job):
        i, j = job.img_queue.popleft()
        it = job.items[i]
        t0 = time.perf_counter()
        a, Hp, Wp = it.images[j]
        soft = self._predict(a, Hp, Wp)
        dt = time.perf_counter() - t0
        self.predict_s += dt; job.t_vision += dt; self.images += 1
        it.softs.append(soft)
        it.images[j] = None   # free the patches

    def run(self):
        try:
            self._run()
        except BaseException as e:  # noqa: BLE001 - never die silently: fail what is queued, refuse new work
            log.exception("vision worker stopped")
            self.failed = f"{type(e).__name__}: {e}"
            self.fail_all("the vision worker stopped; retry later")
            try:
                if self.model is not None:
                    self.model.close()
            except Exception:  # noqa: BLE001
                pass

    def fail_all(self, message):
        """fail every job the worker holds or has queued (called from its own thread, or by the main loop once the
        thread is dead), with status 503; later submits raise ShuttingDown."""
        with self.lock:
            self.closed = True
            jobs = list(self.active); self.active.clear()
            if self.current is not None:
                jobs.append(self.current); self.current = None
            while True:
                try:
                    x = self.q.get_nowait()
                except queue.Empty:
                    break
                if x is not None:
                    jobs.append(x)
            for job in jobs:
                if not job.done.is_set():
                    job.error, job.status = message, 503
                    self.depth -= 1; job.done.set(); self.adm.release()

    def _run(self):
        active = self.active; stop_seen = False; last_work = time.monotonic()
        while True:
            if not active:
                if stop_seen:
                    if self.model is not None:
                        self._unload("shutdown")
                    return
                timeout = None
                if self.model is not None and self.idle_s > 0:
                    timeout = max(0.0, self.idle_s - (time.monotonic() - last_work))
                try:
                    x = self.q.get(timeout=timeout)
                except queue.Empty:
                    try:
                        self._unload(f"{self.idle_s:.0f} s idle")
                    except Exception:  # noqa: BLE001 - a failed close must not stop the worker
                        log.exception("vision unload failed"); self.model = None; self.state = "unloaded"
                    continue
                if x is None:
                    stop_seen = True; continue
                active.append(x)
            while True:
                try:
                    x = self.q.get_nowait()
                except queue.Empty:
                    break
                if x is None:
                    stop_seen = True
                else:
                    active.append(x)
            job = active.popleft(); self.current = job
            try:
                if self.model is None:
                    self._load()
                if job.t_start is None:
                    job.t_start = time.perf_counter()
                self._run_one(job)
            except Exception as e:  # noqa: BLE001 - this request fails; the worker keeps going
                log.exception("vision failed"); job.error = f"{type(e).__name__}: {e}"
                if self.model is None:
                    self.state = "failed"
            last_work = time.monotonic()
            while True:   # arrivals during this predict get their turn before this job's next image
                try:
                    x = self.q.get_nowait()
                except queue.Empty:
                    break
                if x is None:
                    stop_seen = True
                else:
                    active.append(x)
            self.current = None
            if job.error is None and not job.img_queue:
                job.t_start = None   # the text stage measures its own start
                try:
                    self.text.submit(job, "low")
                    with self.lock:
                        self.depth -= 1
                    continue
                except ShuttingDown:
                    job.error, job.status = "the server is shutting down", 503
            if job.error is not None:
                with self.lock:
                    self.depth -= 1
                job.done.set(); self.adm.release()
            else:
                active.append(job)

    def submit(self, job):
        """queue a job; raises ShuttingDown after stop() or once the worker has failed."""
        with self.lock:
            if self.closed:
                raise ShuttingDown()
            self.depth += 1
            self.q.put(job)

    def stop(self):
        with self.lock:
            self.closed = True
            self.q.put(None)


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = collections.Counter()
        self.inputs = self.tokens = self.padded = self.images = 0
        self.lat = {"text": [0.0, 0, [0] * len(LAT_BUCKETS)], "image": [0.0, 0, [0] * len(LAT_BUCKETS)]}
        self.inflight = 0

    def enter(self, d):
        with self.lock:
            self.inflight += d

    def request(self, path, status):
        with self.lock:
            self.requests[(path, status)] += 1

    def embed(self, kind, n_inputs, tokens, padded, images, latency):
        with self.lock:
            self.inputs += n_inputs; self.tokens += tokens; self.padded += padded; self.images += images
            L = self.lat[kind]; L[0] += latency; L[1] += 1
            for k, b in enumerate(LAT_BUCKETS):
                if latency <= b:
                    L[2][k] += 1


def resolve_prompt(req_prompt, model, default_prompt):
    """-> the prompt string to prepend: the request's 'prompt' wins, then a model alias, then --default-prompt.
    "query" / "document" name the EmbeddingGemma prompts; "none" or "" means no prompt; anything else is literal."""
    for p in (req_prompt, ALIASES.get(model), default_prompt):
        if p is not None:
            return PROMPTS.get(p, p)
    return ""


def b64_image(s, where):
    if not isinstance(s, str) or not s:
        raise BadInput(f"{where}: an image must be a non-empty base64 string or a data: URL")
    if s.startswith("data:"):
        head, sep, data = s.partition(",")
        if not sep or ";base64" not in head:
            raise BadInput(f"{where}: only base64 data: URLs are accepted")
        s = data
    elif URL_RE.match(s):   # (no path heuristic: base64 may start with '/', e.g. JPEG '/9j/'; a path is never opened)
        raise BadInput(f"{where}: URLs are never fetched; send the image bytes as base64")
    try:
        return base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError) as e:
        raise BadInput(f"{where}: invalid base64 ({e})") from None


def parse_item(x, k):
    """-> list of ("text", str) | ("image", bytes)"""
    where = f"input[{k}]"
    if isinstance(x, str):
        if not x:
            raise BadInput(f"{where} is an empty string")
        return [("text", x)]
    if isinstance(x, dict) and "content" in x:
        x = x["content"]
    if isinstance(x, dict):
        extra = set(x) - {"text", "image"}
        if extra or not x:
            raise BadInput(f"{where}: an object item takes 'text' and/or 'image' (or 'content'), got {sorted(x) or 'nothing'}")
        parts = []
        for key, v in x.items():
            if key == "text":
                if not isinstance(v, str):
                    raise BadInput(f"{where}.text must be a string")
                parts.append(("text", v))
            else:
                parts.append(("image", b64_image(v, f"{where}.image")))
        return parts
    if isinstance(x, list) and x:
        parts = []
        for j, p in enumerate(x):
            w = f"{where}.content[{j}]"
            if not isinstance(p, dict):
                raise BadInput(f"{w} must be an object with a 'type'")
            t = p.get("type")
            if t == "text" and isinstance(p.get("text"), str):
                parts.append(("text", p["text"]))
            elif t == "image":
                parts.append(("image", b64_image(p.get("image"), w)))
            elif t == "image_url":
                u = p.get("image_url"); u = u.get("url") if isinstance(u, dict) else u
                if not isinstance(u, str) or not u.startswith("data:"):
                    raise BadInput(f"{w}: image_url must be a data: URL; URLs are never fetched")
                parts.append(("image", b64_image(u, w)))
            else:
                raise BadInput(f"{w}: type must be 'text', 'image' or 'image_url'")
        return parts
    raise BadInput(f"{where} must be a string, an object, or a list of content parts")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "embeddinggemma2-ane"
    timeout = 300
    cfg = text = vision = adm = tk = metrics = None

    def setup(self):
        super().setup()
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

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
        t, v = self.text, self.vision
        if path == "/health":
            vis = {"state": v.state if v else "disabled", "loads": v.loads if v else 0, "pid": v.pid if v else None,
                   "last_load_s": round(v.last_load_s, 2) if v and v.last_load_s else None}
            if t.ready.is_set():
                self._send(200, {"status": "ok", "buckets": t.buckets, "max_tokens": t.max_len, "load_s": round(t.load_s, 2),
                                 "skipped_buckets": sorted(getattr(t, "skipped", {})), "vision": vis}, path)
            else:
                self._send(503, {"status": "loading", "loaded": t.loaded, "buckets": len(t.buckets), "vision": vis}, path)
        elif path in ("/v1/models", "/models"):
            dflt = getattr(self.cfg, "default_prompt", None)
            # the plain name's prompt: its own alias prompt if --model-name is an alias (resolve_prompt applies it),
            # else --default-prompt
            own = ALIASES.get(self.cfg.model_name) or ("default" if dflt not in (None, "", "none") else "none")
            ids = [(self.cfg.model_name, own)] + \
                  [(a, p) for a, p in ALIASES.items() if a != self.cfg.model_name]
            self._send(200, {"object": "list", "data": [{
                "id": mid, "object": "model", "created": int(self.cfg.started), "owned_by": "local",
                "prompt": dflt if p == "default" else p,
                "max_tokens": t.max_len, "dimensions": list(MRL_DIMS), "buckets": t.buckets,
                "modalities": ["text", "image"] if v else ["text"]} for mid, p in ids]}, "/v1/models")
        elif path == "/metrics":
            self._send(200, self._metrics_text().encode(), path, "text/plain; version=0.0.4")
        else:
            self._error(404, f"no route for GET {path}", "other")

    def _read_body(self, path):
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            self.close_connection = True
            self._error(411, "chunked bodies are not supported; send Content-Length", path); return None
        try:
            length = int(self.headers.get("Content-Length") or "")
        except ValueError:
            self.close_connection = True
            self._error(411, "Content-Length is required", path); return None
        if length < 0:
            self.close_connection = True
            self._error(400, f"Content-Length is negative ({length})", path); return None
        if length > self.cfg.max_body_bytes:
            self.close_connection = True
            self._error(413, f"body is {length} bytes; the limit is {self.cfg.max_body_bytes}", path); return None
        body = self.rfile.read(length)
        if len(body) != length:
            self.close_connection = True
            self._error(400, f"body ended after {len(body)} of {length} bytes", path); return None
        return body

    def _parse_multipart(self, body):
        ctype = self.headers.get("Content-Type") or ""
        msg = BytesParser(policy=HTTP_POLICY).parsebytes(b"Content-Type: " + ctype.encode("latin-1") + b"\r\n\r\n" + body)
        if not msg.is_multipart():
            raise BadInput("malformed multipart/form-data body", None)
        req, items = {}, []
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition")
            fname = part.get_filename()
            data = part.get_payload(decode=True) or b""
            if fname is not None or name in ("file", "image", "files", "images"):
                if not data:
                    raise BadInput(f"uploaded file {fname or name!r} is empty")
                items.append([("image", data)])
            elif name == "input":
                t = self._utf8(data, "input")
                if not t:
                    raise BadInput("an 'input' text field is empty")
                items.append([("text", t)])
            elif name in ("prompt", "encoding_format", "model"):
                req[name] = self._utf8(data, name)
            elif name == "truncate":
                txt = self._utf8(data, name).strip().lower()
                if txt not in ("true", "false", "1", "0"):
                    raise BadInput("'truncate' must be true or false", "truncate")
                req[name] = txt in ("true", "1")
            elif name == "dimensions":
                txt = self._utf8(data, name)
                try:
                    req[name] = int(txt)
                except ValueError:
                    raise BadInput("'dimensions' must be an integer", "dimensions") from None
            else:
                raise BadInput(f"unknown form field {name!r}", None)
            if len(items) > self.cfg.max_inputs:
                raise BadInput(f"the form has more than {self.cfg.max_inputs} inputs (--max-inputs)")
        if not items:
            raise BadInput("the form has no file or 'input' parts")
        return req, items

    @staticmethod
    def _utf8(data, field):
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            raise BadInput(f"form field {field!r} is not valid UTF-8", field) from None

    def do_POST(self):
        path = self.path.split("?", 1)[0].rstrip("/")
        if path not in ("/v1/embeddings", "/embeddings"):
            self._drain()
            return self._error(404, f"no route for POST {path}", "other")
        path = "/v1/embeddings"
        try:
            self._post(path)
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as e:  # noqa: BLE001 - any unexpected failure is a 500, never a dropped connection
            log.exception("POST failed")
            self.close_connection = True
            try:
                self._error(500, f"internal error: {type(e).__name__}", path, etype="server_error")
            except OSError:
                pass

    def _post(self, path):
        t0 = time.perf_counter()
        body = self._read_body(path)
        if body is None:
            return
        try:
            if (self.headers.get("Content-Type") or "").lower().startswith("multipart/form-data"):
                req, raw_items = self._parse_multipart(body)
            else:
                try:
                    req = json.loads(body)
                except (ValueError, UnicodeDecodeError, RecursionError) as e:
                    return self._error(400, f"body is not valid JSON: {type(e).__name__}: {e}", path)
                if not isinstance(req, dict):
                    return self._error(400, "body must be a JSON object", path)
                inp = req.get("input")
                if isinstance(inp, (str, dict)):
                    inp = [inp]
                if not isinstance(inp, list) or not inp:
                    return self._error(400, "'input' must be a non-empty string, object, or list", path, "input")
                if len(inp) > self.cfg.max_inputs:
                    return self._error(400, f"'input' has {len(inp)} items; the limit is {self.cfg.max_inputs}", path, "input")
                raw_items = [parse_item(x, k) for k, x in enumerate(inp)]
            fmt = req.get("encoding_format") or "float"
            if fmt not in ("float", "base64"):
                raise BadInput(f"'encoding_format' must be 'float' or 'base64', not {fmt!r}", "encoding_format")
            dims = req.get("dimensions")
            if dims is not None and (type(dims) is not int or dims not in MRL_DIMS):
                raise BadInput(f"'dimensions' must be one of {list(MRL_DIMS)} (EmbeddingGemma Matryoshka sizes)", "dimensions")
            prompt = req.get("prompt")
            if prompt is not None and not isinstance(prompt, str):
                raise BadInput("'prompt' must be a string", "prompt")
            model = req.get("model"); model = model if isinstance(model, str) and model else self.cfg.model_name
            prompt = resolve_prompt(prompt, model, getattr(self.cfg, "default_prompt", None))
            truncate = req.get("truncate")
            if truncate is None:   # absent or JSON null: the default
                truncate = False
            if type(truncate) is not bool:
                raise BadInput("'truncate' must be true or false", "truncate")
            n_img = sum(1 for parts in raw_items for p in parts if p[0] == "image")
            if n_img and self.vision is None:
                raise BadInput("this server was started without a vision model (--vision-model)")
            if n_img > self.cfg.max_images:
                raise BadInput(f"the request has {n_img} images; the limit is {self.cfg.max_images} (--max-images)")
        except BadInput as e:
            return self._error(400, str(e), path, e.param)
        if not self.text.ready.is_set():
            return self._error(503, f"loading text models ({self.text.loaded}/{len(self.text.buckets)}); poll GET /health",
                               path, etype="server_error")
        if n_img and self.vision.failed:
            return self._error(503, f"the vision worker stopped ({self.vision.failed}); image requests cannot be served",
                               path, etype="server_error")
        self.metrics.enter(1)
        held = False
        try:
            # take the request slot BEFORE decoding and resizing images, so --max-queue also bounds that memory
            try:
                self.adm.acquire()
            except queue.Full:
                return self._error(503, f"{self.cfg.max_queue} requests are already queued or running (--max-queue); retry later",
                                   path, etype="server_error")
            except ShuttingDown:
                self.close_connection = True
                return self._error(503, "the server is shutting down", path, etype="server_error")
            held = True
            try:
                items = self._build_items(raw_items, prompt, truncate)
            except BadInput as e:
                return self._error(400, str(e), path, e.param)
            except MM.ImageError as e:
                return self._error(400, str(e), path, "input")
            job = Job(items)
            try:
                if job.n_images:
                    self.vision.submit(job)
                else:
                    self.text.submit(job, "high")
            except ShuttingDown:
                self.close_connection = True
                return self._error(503, "the server is shutting down" if not (job.n_images and self.vision.failed)
                                   else "the vision worker stopped; retry later", path, etype="server_error")
            held = False   # the workers release the slot from here on
            self._reply(job, dims, fmt, model, path, t0)
        finally:
            if held:
                self.adm.release()
            self.metrics.enter(-1)

    def _build_items(self, raw_items, prompt, truncate=False):
        items = []
        mx = self.text.max_len
        guard = getattr(self.cfg, "prefix_guard", True)
        for k, parts in enumerate(raw_items):
            add = prompt and not (guard and parts[0][0] == "text" and EG_PREFIX_RE.match(parts[0][1]))
            imgs, ntoks, rparts = [], [], ([("text", prompt)] if add else [])
            for kind, val in parts:
                if kind == "image":
                    if len(imgs) >= self.cfg.max_images_per_input:
                        raise BadInput(f"input[{k}] has more than {self.cfg.max_images_per_input} images (--max-images-per-input)")
                    try:
                        a = MM.resize_u8(MM.decode(val), self.cfg.resize)
                    except MM.ImageError as e:
                        raise BadInput(f"input[{k}]: {e}") from None
                    Hp, Wp = a.shape[0] // MM.PATCH, a.shape[1] // MM.PATCH
                    imgs.append((a, Hp, Wp)); ntoks.append(Hp * Wp // 9)
                rparts.append((kind, val))
            ids = self.tk.encode(MM.render(rparts, ntoks)).ids
            if len(ids) > mx:
                if truncate and not imgs:
                    ids = ids[:mx - 1] + ids[-1:]   # keep <bos> ... and the closing <eos>
                elif truncate:
                    raise BadInput(f"input[{k}] is {len(ids)} tokens with images; the maximum is {mx}, and 'truncate' only "
                                   "applies to text-only items. Split it")
                else:
                    raise BadInput(f"input[{k}] is {len(ids)} tokens (images count about 280 each); the maximum is {mx}. "
                                   f"Split it into chunks (or send \"truncate\": true to cut it to the first {mx} tokens)")
            items.append(Item(ids, imgs))
        return items

    def _reply(self, job, dims, fmt, model, path, t0):
        job.done.wait()
        if job.error:
            if job.status == 503:
                return self._error(503, job.error, path, etype="server_error")
            return self._error(500, f"inference failed: {job.error}", path, etype="server_error")
        V = job.out
        if dims is not None and dims != V.shape[1]:
            V = V[:, :dims]
            V = V / np.linalg.norm(V, axis=1, keepdims=True)
        if fmt == "base64":
            data = [{"object": "embedding", "index": i, "embedding": base64.b64encode(v.astype("<f4").tobytes()).decode()} for i, v in enumerate(V)]
        else:
            data = [{"object": "embedding", "index": i, "embedding": v.tolist()} for i, v in enumerate(V)]
        ntok = sum(len(it.ids) for it in job.items)
        self._send(200, {"object": "list", "data": data, "model": model,
                         "usage": {"prompt_tokens": ntok, "total_tokens": ntok, "images": job.n_images}}, path)
        self.metrics.embed("image" if job.n_images else "text", len(job.items), ntok, job.padded, job.n_images, time.perf_counter() - t0)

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
        m, t, v = self.metrics, self.text, self.vision
        with m.lock:
            L = ["# TYPE eg2_embed_requests_total counter"]
            L += [f'eg2_embed_requests_total{{path="{p}",status="{s}"}} {n}' for (p, s), n in sorted(m.requests.items())]
            L += ["# TYPE eg2_embed_inputs_total counter", f"eg2_embed_inputs_total {m.inputs}",
                  "# TYPE eg2_embed_tokens_total counter", f"eg2_embed_tokens_total {m.tokens}",
                  "# TYPE eg2_embed_padded_tokens_total counter", f"eg2_embed_padded_tokens_total {m.padded}",
                  "# TYPE eg2_embed_images_total counter", f"eg2_embed_images_total {m.images}",
                  "# TYPE eg2_embed_request_seconds histogram"]
            for kind, (s, c, h) in m.lat.items():
                for b, n in zip(LAT_BUCKETS, h):
                    L.append(f'eg2_embed_request_seconds_bucket{{kind="{kind}",le="{b}"}} {n}')
                L += [f'eg2_embed_request_seconds_bucket{{kind="{kind}",le="+Inf"}} {c}',
                      f'eg2_embed_request_seconds_sum{{kind="{kind}"}} {s:.6f}', f'eg2_embed_request_seconds_count{{kind="{kind}"}} {c}']
        L += ["# TYPE eg2_text_predict_seconds_sum counter", f"eg2_text_predict_seconds_sum {t.predict_s:.6f}",
              "# TYPE eg2_queue_depth gauge", f'eg2_queue_depth{{lane="text_high"}} {t.depth["high"]}',
              f'eg2_queue_depth{{lane="text_low"}} {t.depth["low"]}', f'eg2_queue_depth{{lane="vision"}} {v.depth if v else 0}',
              "# TYPE eg2_requests_outstanding gauge", f"eg2_requests_outstanding {self.adm.outstanding}",
              "# TYPE eg2_ready gauge", f"eg2_ready {int(t.ready.is_set())}",
              "# TYPE eg2_vision_loaded gauge", f"eg2_vision_loaded {int(bool(v and v.state == 'ready'))}",
              "# TYPE eg2_vision_loads_total counter", f"eg2_vision_loads_total {v.loads if v else 0}",
              "# TYPE eg2_vision_unloads_total counter", f"eg2_vision_unloads_total {v.unloads if v else 0}",
              "# TYPE eg2_vision_predict_seconds_sum counter", f"eg2_vision_predict_seconds_sum {v.predict_s if v else 0:.6f}",
              "# TYPE process_max_rss_bytes gauge",
              f"process_max_rss_bytes {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)}"]
        return "\n".join(L) + "\n"


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--text-models", default="pkg/c", help="directory of eg2-<S>.mlmodelc text buckets; only buckets with "
                    "the build marker eg2.attn=mqa-fold are loaded (others are skipped with a warning)")
    ap.add_argument("--allow-unmarked-buckets", action="store_true",
                    help="also load buckets built before the marker existed (never an unmarked one of 1985-2112 tokens), with a warning")
    ap.add_argument("--vision-model", default=None, help="vision .mlmodelc, or comma-separated stage packages in layer order "
                    "(recommended on the ANE: text queries then wait at most one stage); omit for a text-only server")
    ap.add_argument("--vision-yield-max-s", type=float, default=2.0, help="max wait of the vision child for text queries at a stage boundary")
    ap.add_argument("--weights", default="weights", help="dir with tokenizer.json, embed_f16.npy, vision_pos_f32.npy")
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8096)
    ap.add_argument("--model-name", default="embeddinggemma-2-ane", help="the id /v1/models lists and the plain model name")
    ap.add_argument("--default-prompt", default=None, metavar="query|document|none|LITERAL",
                    help="prompt for requests that set neither 'prompt' nor a prompt alias as 'model' (default: none, "
                         "i.e. nothing is added; the aliases embeddinggemma-2-query / -document always select theirs)")
    ap.add_argument("--no-prefix-guard", dest="prefix_guard", action="store_false",
                    help="always prepend the prompt, even to text that already starts with an EmbeddingGemma prefix")
    ap.add_argument("--vision-cu", choices=("ane", "gpu", "cpu"), default="ane", help="compute units for the vision model")
    ap.add_argument("--vision-idle-s", type=float, default=600, help="unload the vision model after this many idle seconds (0 = never)")
    ap.add_argument("--resize", choices=("torch", "pil"), default="torch", help="image resize: torch = bit-exact with ST (default)")
    ap.add_argument("--slice", type=int, default=8, help="text inputs per turn before serving the next request")
    ap.add_argument("--low-every", type=int, default=4, help="HIGH-lane slices between LOW-lane turns while both wait")
    ap.add_argument("--max-inputs", type=int, default=2048)
    ap.add_argument("--max-images", type=int, default=64, help="max images per request")
    ap.add_argument("--max-images-per-input", type=int, default=8)
    ap.add_argument("--max-body-mb", type=float, default=64)
    ap.add_argument("--max-queue", type=int, default=256)
    ap.add_argument("--drain-s", type=float, default=60)
    ap.add_argument("--log-requests", action="store_true")
    cfg = ap.parse_args(argv)
    cfg.max_body_bytes = int(cfg.max_body_mb * 1024 * 1024); cfg.started = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    for mod in ("transformers",):
        sys.modules.setdefault(mod, None)   # coremltools would import it; nothing here uses it

    from tokenizers import Tokenizer
    adm = Admission(cfg.max_queue)
    text = TextWorker(cfg.text_models, os.path.join(cfg.weights, "embed_f16.npy"), max(1, cfg.slice), cfg.low_every, adm,
                      cfg.allow_unmarked_buckets)
    vision = VisionWorker(cfg.vision_model, os.path.join(cfg.weights, "vision_pos_f32.npy"), cfg.vision_cu, cfg.vision_idle_s,
                          text, adm, cfg.vision_yield_max_s) if cfg.vision_model else None
    Handler.cfg, Handler.text, Handler.vision, Handler.adm = cfg, text, vision, adm
    Handler.tk = Tokenizer.from_file(os.path.join(cfg.weights, "tokenizer.json")); Handler.metrics = Metrics()
    httpd = Server((cfg.host, cfg.port), Handler)
    log.info("listening on http://%s:%d (pid %d); %d text buckets; vision %s (%s, lazy, idle unload %s s)", cfg.host, cfg.port,
             os.getpid(), len(text.buckets), cfg.vision_model or "off", cfg.vision_cu, cfg.vision_idle_s)
    stop = threading.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.set())
    threading.Thread(target=httpd.serve_forever, name="http", daemon=True).start()
    text.start()
    if vision:
        vision.start()
    while not stop.wait(0.5):
        if text.failed or not text.is_alive():
            log.error("text worker stopped: %s", text.failed or "exited"); httpd.shutdown(); return 1
        if vision and not vision.is_alive():
            if not vision.failed:
                vision.failed = "exited"; log.error("vision worker stopped; image requests now get 503")
            vision.fail_all("the vision worker stopped; retry later")   # anything queued after it died
    with adm.lock:
        adm.stopping = True
    if not text.ready.is_set():
        log.info("shutting down while loading"); httpd.shutdown(); return 0
    log.info("shutting down: finishing %d accepted requests (up to %d s)", adm.outstanding, cfg.drain_s)
    t_end = time.monotonic() + cfg.drain_s
    if vision:
        vision.stop(); vision.join(timeout=max(0.0, t_end - time.monotonic()))
    text.stop(); text.join(timeout=max(0.0, t_end - time.monotonic()))
    while Handler.metrics.inflight and time.monotonic() < t_end:
        time.sleep(0.05)
    if text.is_alive() or (vision and vision.is_alive()) or Handler.metrics.inflight:
        log.warning("drain timed out: %d requests dropped", adm.outstanding)
    httpd.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
