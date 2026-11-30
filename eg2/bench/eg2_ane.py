"""EmbeddingGemma 2 (google/embeddinggemma-2 @914f7f89) TEXT path re-implemented for Core ML / ANE conversion.

Mirrors transformers 5.24.1 models/embedding_gemma2/modeling_embedding_gemma2.py (EmbeddingGemma2TextModel) +
sentence-transformers mean pooling (include_prompt) + Normalize:
  h0 = embed[ids] * sqrt(512)
  pli = RMSNorm_w(reshape(per_layer_model_projection(h0) * 512^-0.5, [S, 24, 512]))         (PLE, projection-only)
  per layer i (24; sliding = all but 5/11/17/23):
    a  = attn(RMSNorm_w(h)); h += post_attention_norm(a)
         q/k: RMSNorm_w per head (q_norm/k_norm), v: RMSNorm without weight (v_norm); RoPE (sliding: hd 256,
         theta 1e4; full: hd 512, theta 1e6, full rotary); scaling 1.0 (no 1/sqrt(d)); no softcap;
         sliding: 4 q heads / 2 kv, |q-k| <= 512 bidirectional; full: 4 q heads / 1 kv, head_dim 512
         (full layers: the shared kv head is used through an exact fold of the query heads into the sequence axis,
         not a repeat; see ATTN)
    m  = down(gelu_tanh(gate(x)) * up(x)), x = pre_ff_norm(h); h += post_ff_norm(m)
    p  = proj(gelu_tanh(ple_gate(h)) * pli[:, :, i]);  h += post_ple_norm(p)      <- reads the RAW residual
    h *= layer_scalar[i]
  h = RMSNorm_w(h); e = embedding_projection(h) (512 -> 768); mean-pool over attention mask; L2-normalise
Gemma-4 RMSNorm multiplies by w directly (no 1+w as in Gemma 3 / EG-300M).

fp16 folds (exact in real arithmetic; norm eps scaled by the square of the fold):
  ALPHA  residual stream scale: h0 * ALPHA, post-norm gains * ALPHA, residual-reading norms eps * ALPHA^2,
         ple_gate weights / ALPHA (the PLE gate is a LINEAR reader of the residual, so it must be unscaled).
  BETA   per-layer power of two on up_proj (gelu(gate)*up -> down -> post_ff_norm is scale-invariant).
  GAMMA  per-layer power of two on the PLE input slice pli[:, :, i] (gelu(g)*pli -> proj -> post_ple_norm).
  RC     pre-scale inside residual-reading norms so x^2 stays in fp16 range.
  OUTS   scale before the final L2 normalise (sum of squares of the 768-d vector).
Input: either input_ids (embedding gather in-graph, fp16 table in the package) or EMBEDS (client gathers rows of
the bf16->fp16 table, graph multiplies by sqrt(512)*ALPHA): see EG2(emb_in=...).
"""
import math, os, json, torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # eg2/
# The model: a local snapshot directory (EG2_HF=/path/to/snapshot) or the Hugging Face repo at the revision every
# number in eg2/README.md used (downloaded into the Hugging Face cache by hf_dir()).
HF_REPO = "google/embeddinggemma-2"
HF_REV = "914f7f89142e33e77833254d9c9b90c3cef7303b"
HF = os.environ.get("EG2_HF", HF_REPO)
WFILE = os.path.join(ROOT, "weights", "eg2-text.safetensors")
TOKJ = os.path.join(ROOT, "weights", "tokenizer.json")
CORPUS = os.path.join(ROOT, "..", "data", "corpus.json")   # the repo's public benchmark text (data/THIRD_PARTY.md)
H, NH, NL, PLD, EMB = 512, 4, 24, 512, 768
FULL = {5, 11, 17, 23}
WIN = 512  # inclusive radius
DP = "title: none | text: "
QP = "task: search result | query: "

STATS = None
FP16SIM = False   # round every recorded intermediate to fp16 (overflow -> inf)
FTZ = False       # with FP16SIM: flush fp16 subnormals (|x| < 2^-14) to zero, as the ANE appears to
PS = {}           # per-site RMSNorm prescale (power of two), name -> c; missing -> RC for residual readers, else 1
NORM_PLAIN = True
GELU = "tanh"   # "tanh" explicit (g*g*g, never pow: coremltools re-fuses it to the native gelu op) | "op"
RC = 1.0
OUTS = 1.0
NLAYERS = 24
# attention form of the full layers: "mqa-fold" (default; the exact MQA fold) or "repeat" (transformers'
# repeat_interleave of the single kv head; wrong on the ANE at S = 2048, kept for the repro only)
ATTN = "mqa-fold"
ATTN_FORMS = ("mqa-fold", "repeat")
# written into every package's user_defined_metadata by convert.py; the server refuses buckets without it
CONVERTER_VERSION = 2


def t(name, x):
    if STATS is not None:
        a = x.detach().abs()
        v = float(a.max()); STATS[name] = max(STATS.get(name, 0.0), v)
        nz = a[a > 0]
        if nz.numel():  # smallest nonzero magnitude at the 0.1% quantile: underflow risk (fp16 normal min 6.1e-5)
            q = float(torch.quantile(nz.flatten()[:: max(1, nz.numel() // 200000)].float(), 0.001))
            k = name + ".q001"; STATS[k] = min(STATS.get(k, 1e30), q)
    if FP16SIM:
        x = x.half().float()
        if FTZ:
            x = torch.where(x.abs() < 6.103515625e-05, torch.zeros_like(x), x)
    return x


def hf_dir():
    """local snapshot directory of the model: EG2_HF if it is a directory, else the pinned revision of
    google/embeddinggemma-2 from the Hugging Face cache (downloaded on first use; not gated)."""
    if os.path.isdir(HF):
        return HF
    from huggingface_hub import snapshot_download
    return snapshot_download(HF, revision=HF_REV)


def load_weights():
    from safetensors.torch import load_file
    return {k: v.float() for k, v in load_file(WFILE).items()}


def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(TOKJ)


def rope(theta, hd, n):
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    f = torch.outer(torch.arange(n, dtype=torch.float32), inv)
    e = torch.cat((f, f), -1)
    return e.cos(), e.sin()


def rot(x):
    a, b = x.chunk(2, -1)
    return torch.cat((-b, a), -1)


def site(name):
    return name.split(".", 1)[1] if name.startswith("L") else name


def rms(x, w, eps, name, c=1.0):
    """x * (mean(x^2)+eps)^-1/2 * w ; w None = no weight. c pre-scales x (eps * c^2): exact.
    PS[name] (calibrated per call site, power of two) overrides c."""
    c = PS.get(name, c)
    if c != 1.0:
        x = x * c; eps = eps * c * c
    t(name + ".in", x)
    ms = t(name + ".ms", t(name + ".sq", x * x).mean(-1, keepdim=True))
    y = x * torch.rsqrt(ms + eps)
    if w is not None:
        y = y * w
    return t(name + ".out", y)


def gelu(g):
    if GELU == "tanh":
        return 0.5 * g * (1.0 + torch.tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)))
    return F.gelu(g, approximate="tanh")


def lin(w):
    m = torch.nn.Linear(w.shape[1], w.shape[0], bias=False)
    m.weight.data = w.clone()
    return m


class Layer(torch.nn.Module):
    def __init__(self, W, i, eps):
        super().__init__()
        p = f"layers.{i}."
        self.i, self.full = i, i in FULL
        self.hd = 512 if self.full else 256
        self.nkv = 1 if self.full else 2
        self.q, self.k, self.v, self.o = (lin(W[p + f"self_attn.{n}_proj.weight"]) for n in "qkvo")
        self.qn = W[p + "self_attn.q_norm.weight"]; self.kn = W[p + "self_attn.k_norm.weight"]
        self.ln1 = W[p + "input_layernorm.weight"]; self.ln2 = W[p + "post_attention_layernorm.weight"]
        self.ln3 = W[p + "pre_feedforward_layernorm.weight"]; self.ln4 = W[p + "post_feedforward_layernorm.weight"]
        self.g, self.u, self.d = (lin(W[p + f"mlp.{n}_proj.weight"]) for n in ("gate", "up", "down"))
        self.pg = lin(W[p + "ple_block.per_layer_input_gate.weight"]); self.pp = lin(W[p + "ple_block.per_layer_projection.weight"])
        self.ln5 = W[p + "ple_block.post_per_layer_input_norm.weight"]
        self.ls = float(W[p + "layer_scalar"].reshape(-1)[0])
        self.eps = eps
        self.eps_res = eps; self.eps_up = eps; self.eps_ple = eps; self.post_gain = 1.0

    def forward(self, h, cos, sin, mask, pli):
        P = f"L{self.i}."
        S = h.shape[1]; hd, nkv = self.hd, self.nkv
        x = rms(h, self.ln1, self.eps_res, P + "ln1", RC)
        q = t(P + "q", self.q(x)).view(1, S, NH, hd).transpose(1, 2)
        k = t(P + "k", self.k(x)).view(1, S, nkv, hd).transpose(1, 2)
        v = t(P + "v", self.v(x)).view(1, S, nkv, hd).transpose(1, 2)
        q = rms(q, self.qn, self.eps, P + "qn")
        k = rms(k, self.kn, self.eps, P + "kn")
        v = rms(v, None, self.eps, P + "vn")
        q = q * cos + rot(q) * sin
        k = k * cos + rot(k) * sin
        if nkv == 1 and ATTN == "mqa-fold":
            # full layers (4 query heads, 1 kv head), the default: exact MQA fold. The query heads go into the sequence
            # axis, [1,1,4S,512] @ [1,1,512,S]; the padding row [1,1,1,S] broadcasts over the 4S rows; no repeat.
            # Same products and sums as the repeat form (bit-identical in fp32 torch).
            s = t(P + "scores", torch.matmul(q.reshape(1, 1, NH * S, hd), k.transpose(-1, -2)))  # scaling 1.0
            w = torch.softmax(s + mask, -1)
            c = torch.matmul(w, v).reshape(1, NH, S, hd)
        else:
            # transformers' form: kv heads repeated to NH (a tile op in the graph). In the full layers this is WRONG on
            # the ANE for query heads 1..3 at some lengths (S = 2048 here; ATTN="repeat" keeps it for the repro). The
            # sliding layers (4 query / 2 kv heads) keep it: their folds were exact too but measured slower (README).
            k = k.repeat_interleave(NH // nkv, 1)
            v = v.repeat_interleave(NH // nkv, 1)
            s = t(P + "scores", torch.matmul(q, k.transpose(-1, -2)))  # scaling 1.0
            w = torch.softmax(s + mask, -1)
            c = torch.matmul(w, v)
        c = c.transpose(1, 2).reshape(1, S, NH * hd)
        ao = t(P + "o", self.o(c))
        h = t(P + "res1", h + rms(ao, self.ln2 * self.post_gain, self.eps, P + "ln2"))
        x = rms(h, self.ln3, self.eps_res, P + "ln3", RC)
        g = t(P + "gate", self.g(x)); u = t(P + "up", self.u(x))
        m = t(P + "gu", gelu(g) * u)
        do = t(P + "down", self.d(m))
        h = t(P + "res2", h + rms(do, self.ln4 * self.post_gain, self.eps_up, P + "ln4"))
        pg = t(P + "pgate", self.pg(h))
        pm = t(P + "pgu", gelu(pg) * pli)
        po = t(P + "pproj", self.pp(pm))
        h = t(P + "res3", h + rms(po, self.ln5 * self.post_gain, self.eps_ple, P + "ln5"))
        return h * self.ls


class EG2(torch.nn.Module):
    """forward(x, attention_mask int [1,S]) -> [1,768] L2-normalised.
    emb_in="ids": x = input_ids int [1,S]; emb_in="embeds": x = raw table rows [1,S,512] (fp16 at run time)."""

    def __init__(self, W, seq, emb_in="ids"):
        super().__init__()
        self.eps = 1e-6
        self.emb_in = emb_in
        if emb_in == "ids":
            self.emb = W["embed_tokens.weight"]
        self.emb_scale = math.sqrt(H)  # fp32 reference: embed_scale buffer = 512**0.5 in fp32
        self.plp = lin(W["ple.per_layer_model_projection.weight"]); self.plp_scale = H ** -0.5
        self.pln = W["ple.per_layer_projection_norm.weight"][None, :].repeat(NL, 1)  # [24,512]; GAMMA folds per row
        self.eps_pln = self.eps
        self.layers = torch.nn.ModuleList([Layer(W, i, self.eps) for i in range(NL)])
        self.fn = W["norm.weight"]; self.eps_res = self.eps
        self.proj = lin(W["embedding_projection.weight"])
        self.seq = seq
        gc, gs = rope(1_000_000.0, 512, seq); lc, ls = rope(10_000.0, 256, seq)
        for nm, v in (("gc", gc), ("gs", gs), ("lc", lc), ("ls_", ls)):
            self.register_buffer(nm, v, persistent=False)
        pos = torch.arange(seq)
        self.register_buffer("win", ((pos[:, None] - pos[None, :]).abs() > WIN).float() * -10000.0, persistent=False)

    def forward(self, x, attention_mask):
        if self.emb_in == "ids":
            e = F.embedding(x.long(), self.emb)
        else:
            e = x
        h = t("embed", e * self.emb_scale)
        pl = t("plp", self.plp(h) * self.plp_scale).view(1, self.seq, NL, PLD)
        pli = rms(pl, self.pln, self.eps_pln, "pln")  # [1,S,24,512]
        am = attention_mask.float()
        pad = (1.0 - am)[:, None, None, :] * -10000.0
        smask = pad + self.win[None, None]
        for i, L in enumerate(self.layers[:NLAYERS]):
            if L.full:
                h = L(h, self.gc, self.gs, pad, pli[:, :, i, :])
            else:
                h = L(h, self.lc, self.ls_, smask, pli[:, :, i, :])
        h = rms(h, self.fn, self.eps_res, "final", RC)
        m = am[:, :, None]
        pooled = t("pooled", (h * (m / m.sum(1, keepdim=True).clamp(min=1.0))).sum(1))
        o = t("proj", self.proj(pooled) * OUTS)
        return F.normalize(o, p=2.0, dim=1)


@torch.no_grad()
def fold_scales(m, alpha=1.0, beta=1.0, gamma=1.0):
    """exact folds; beta / gamma float or per-layer list. See module doc."""
    bs = beta if isinstance(beta, (list, tuple)) else [beta] * NL
    gs = gamma if isinstance(gamma, (list, tuple)) else [gamma] * NL
    m.emb_scale *= alpha
    # PLE: per_layer_model_projection reads h0 (scaled by alpha) -> its RMSNorm is invariant with eps*alpha^2
    m.eps_pln = m.eps * alpha * alpha
    m.eps_res = m.eps * alpha * alpha
    for i, (L, b, g) in enumerate(zip(m.layers, bs, gs)):
        L.post_gain = alpha
        L.eps_res = L.eps * alpha * alpha
        L.pg.weight.mul_(1.0 / alpha)
        L.u.weight.mul_(b); L.eps_up = L.eps * b * b
        m.pln[i].mul_(g); L.eps_ple = L.eps * g * g
    return m


@torch.no_grad()
def calib_ps(make, texts, tk, target=16.0):
    """per-site norm prescale: power of two so max|x*c| ~ target (x^2 <= target^2 well inside fp16).
    make(S) -> the (already folded) model for length S."""
    global STATS
    STATS = {}; old = dict(PS); PS.clear()
    for x in texts:
        ids = tk.encode(x).ids
        make(len(ids))(torch.tensor([ids]), torch.ones(1, len(ids), dtype=torch.int32))
    ps = {k[:-3]: 2.0 ** round(math.log2(target / v)) for k, v in STATS.items() if k.endswith(".in") and v > 0}
    STATS = None; PS.update(old)
    return ps


def calib_texts(C=None):
    """calibration texts disjoint from the fid set (chunks 0-49 + the 10 queries) and the long set (chunks 100+):
    chunks 50-61 with the document prompt + the first 12 words of chunks 62-64 as query-like short texts."""
    C = C or corpus()
    return [DP + d for d in C["embed"][50:62]] + [QP + " ".join(d.split()[:12]) for d in C["embed"][62:65]]


def corpus():
    return json.load(open(CORPUS))


def fid_texts(C=None):
    C = C or corpus()
    return [DP + d for d in C["embed"][:50]] + [QP + q for q in C["queries"]]


def long_texts(tk, C=None, targets=(1700, 2000, 2600, 3000, 3600, 4000, 6000, 8000)):
    """public long documents: consecutive corpus chunks 100.. joined with blank lines until >= target tokens
    (cut to the target by whole chunks + a token-level truncation done by the tokenizer at use time)."""
    C = C or corpus(); out = []; j = 100
    for T in targets:
        parts = []; txt = ""
        while True:
            parts.append(C["embed"][j % 256]); j += 1
            txt = DP + "\n\n".join(parts)
            if len(tk.encode(txt).ids) >= T: break
        ids = tk.encode(txt).ids
        if len(ids) > T + 200:  # trim the last chunk by characters so the doc lands near the target
            last = parts[-1]
            lo, hi = 0, len(last)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if len(tk.encode(DP + "\n\n".join(parts[:-1] + [last[:mid]])).ids) <= T: lo = mid
                else: hi = mid - 1
            txt = DP + "\n\n".join(parts[:-1] + [last[:lo]])
        out.append(txt)
    return out


@torch.no_grad()
def calib(W, texts, tk, key, target, seq_of=lambda n: n):
    """per-layer power-of-two scale so max|key| ~ target on the given texts (fp32 graph, unscaled)."""
    global STATS
    STATS = {}
    for x in texts:
        ids = tk.encode(x).ids
        m = EG2(W, len(ids)).eval()
        m(torch.tensor([ids]), torch.ones(1, len(ids), dtype=torch.int32))
    b = [2.0 ** round(math.log2(target / STATS[f"L{i}.{key}"])) for i in range(NL)]
    STATS = None
    return b
