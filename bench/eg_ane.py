"""EmbeddingGemma-300M re-implemented for Core ML / ANE conversion.

Follows the attention rewrite of the erjigit17/embeddinggemma-300m-ane-coreml port (window |q-k| < 257 on
sliding layers, padding mask, mean pool over attention_mask, 2_Dense, 3_Dense, L2 normalise), plus:
  * optional fp16-safety rescaling (exact in real arithmetic, see fold_scales()):
      - residual stream scaled by ALPHA (embeddings * ALPHA, post-norm gains * ALPHA); every reader of the
        residual is an RMSNorm, so outputs are unchanged up to eps;
      - o_proj, up_proj, q_proj, k_proj weights scaled by BETA (their outputs feed only scale-invariant norms
        (o_proj -> post_attention_layernorm, up -> down -> post_feedforward_layernorm, q/k -> q_norm/k_norm));
  * fixed SEQ (buckets) or dynamic length (rope/window computed from the runtime length);
  * a STATS hook that records max|x| at every interesting tensor (fp32 probe) and an FP16SIM mode that rounds
    every intermediate to fp16 (overflow -> inf) to predict fp16 behaviour before converting.
"""
import math, os, torch
import torch.nn.functional as F

MODEL = "unsloth/embeddinggemma-300m"
H, NH, NKV, HD = 768, 3, 1, 256
SLIDING_WINDOW = 257
LAYER_TYPES = (["sliding_attention"] * 5 + ["full_attention"]) * 4
DP = "title: none | text: "
QP = "task: search result | query: "

STATS = None      # dict name -> max|x| when probing
FP16SIM = False   # round intermediates to fp16


def t(name, x):
    if STATS is not None:
        v = float(x.detach().abs().max()); STATS[name] = max(STATS.get(name, 0.0), v)
    if FP16SIM:
        x = x.half().float()
    return x


def rope(theta, n):
    inv = 1.0 / (theta ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD))
    f = torch.outer(torch.arange(n, dtype=torch.float32), inv)
    e = torch.cat((f, f), -1)
    return e.cos(), e.sin()


def rot(x):
    a, b = x.chunk(2, -1)
    return torch.cat((-b, a), -1)


NORM = "plain"  # "plain" | "ln" | "max"
SMAX = "plain"  # "plain" | "maxsub"
GELU = "op"  # "op" (MIL gelu) | "tanh" (explicit 0.5x(1+tanh(..)))
LOCAL_BQ = 0  # >0: block-local sliding-window attention with query blocks of this size (fixed S >= 1024)
NLAYERS = 24  # diagnostics: run only the first N layers
RC = 1.0  # pre-scale inside residual-reading norms (ln1, ln3, final): exact, keeps x^2 in fp16 range


def rms(x, w, eps, name, c=1.0, gain=1.0):
    """Gemma RMSNorm x/rms(x)*(1+w); c pre-scales x (and eps) so x^2 stays in fp16 range; gain is folded into
    the (1+w) constant so a large normalised value times a small gain never materialises."""
    if c != 1.0:
        x = x * c
        eps = eps * c * c
    if NORM == "max":  # divide by the row max first: x^2 in [0,1], nothing material underflows (ANE flushes fp16
        # subnormals); eps kept exact as (sqrt(eps)/s)^2 so it never becomes an fp16 subnormal itself
        s = x.abs().amax(-1, keepdim=True).clamp(min=1e-3)
        inv = 1.0 / s
        xs = x * inv
        ms = t(name + ".ms", xs.pow(2).mean(-1, keepdim=True))
        e = (math.sqrt(eps) * inv).pow(2)
        return t(name + ".out", xs * torch.rsqrt(ms + e) * ((1.0 + w) * gain))
    if NORM == "ln":  # RMSNorm as layer_norm over [x, -x] (zero mean -> var = mean(x^2)); native MIL layer_norm
        D = x.shape[-1]
        y = F.layer_norm(torch.cat((x, -x), -1), (2 * D,), eps=eps)
        return t(name + ".out", y[..., :D] * ((1.0 + w) * gain))
    ms = t(name + ".ms", x.pow(2).mean(-1, keepdim=True))
    return t(name + ".out", x * torch.rsqrt(ms + eps) * ((1.0 + w) * gain))


class Layer(torch.nn.Module):
    def __init__(self, L, i):
        super().__init__()
        a = L.self_attn
        self.i = i
        self.q, self.k, self.v, self.o = a.q_proj, a.k_proj, a.v_proj, a.o_proj
        self.qn, self.kn = a.q_norm.weight, a.k_norm.weight
        self.ln1, self.ln2 = L.input_layernorm.weight, L.post_attention_layernorm.weight
        self.ln3, self.ln4 = L.pre_feedforward_layernorm.weight, L.post_feedforward_layernorm.weight
        self.g, self.u, self.d = L.mlp.gate_proj, L.mlp.up_proj, L.mlp.down_proj
        self.eps = L.input_layernorm.eps
        self.post_gain = 1.0  # ALPHA folded here (multiplies the (1+w) of post norms)
        self.eps_res = self.eps; self.eps_up = self.eps; self.eps_v = self.eps  # eps for residual-reading norms / post-FF norm, scaled with the folds

    def forward(self, h, cos, sin, mask, local=None):
        p = f"L{self.i}."
        B, S, _ = h.shape
        x = rms(h, self.ln1, self.eps_res, p + "ln1", RC)
        q = t(p + "q", self.q(x)).view(1, -1, NH, HD).transpose(1, 2)
        k = t(p + "k", self.k(x)).view(1, -1, NKV, HD).transpose(1, 2)
        v = t(p + "v", self.v(x)).view(1, -1, NKV, HD).transpose(1, 2)
        q = rms(q, self.qn, self.eps, p + "qn")
        k = rms(k, self.kn, self.eps, p + "kn")
        q = q * cos + rot(q) * sin
        k = k * cos + rot(k) * sin
        if local is not None:  # block-local sliding attention: query block of Bq attends to keys [s-256, s+Bq+256)
            Bq, S_, lmask = local
            nb = S_ // Bq; nw = 1 + 512 // Bq
            qb = q.reshape(NH, nb, Bq, HD)
            def win(x):  # [1,1,S,HD] -> [1, nb, Bq+512, HD] overlapping key windows (zero-padded edges, masked)
                xp = F.pad(x.reshape(1, S_, HD), (0, 0, 256, 256)).reshape(1, nb + nw - 1, Bq, HD)
                return torch.cat([xp[:, j:j + nb] for j in range(nw)], 2)
            kw, vw = win(k), win(v)
            s = torch.matmul(qb, kw.transpose(-1, -2)) * (1.0 / math.sqrt(256)) + lmask
            w = torch.softmax(s, -1)
            c = torch.matmul(w, vw).reshape(1, NH, S_, HD).transpose(1, 2).reshape(1, -1, NH * HD)
        else:
            k = k.repeat_interleave(NH // NKV, 1)
            v = v.repeat_interleave(NH // NKV, 1)
            s = t(p + "scores", torch.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(256)))
            s = s + mask
            if SMAX == "maxsub":
                s = s - s.amax(-1, keepdim=True)
            w = torch.softmax(s, -1)
            c = torch.matmul(w, v).transpose(1, 2).reshape(1, -1, NH * HD)
        ao = t(p + "o", self.o(c))
        h = t(p + "res1", h + rms(ao, self.ln2, self.eps_v, p + "ln2", gain=self.post_gain))
        x = rms(h, self.ln3, self.eps_res, p + "ln3", RC)
        g = t(p + "gate", self.g(x)); u = t(p + "up", self.u(x))
        if GELU == "sigmoid":  # identical function: 0.5(1+tanh z) = sigmoid(2z)
            ga = g * torch.sigmoid(1.5957691216057308 * (g + 0.044715 * g * g * g))
        elif GELU == "tanh":  # keep g*g*g: with pow(g, 3), coremltools' fuse_gelu_tanh_approximation pass turns this
            # back into the native gelu op, which loses precision on the ANE
            ga = 0.5 * g * (1.0 + torch.tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)))
        else:
            ga = F.gelu(g, approximate="tanh")
        m = t(p + "gu", ga * u)
        do = t(p + "down", self.d(m))
        return t(p + "res2", h + rms(do, self.ln4, self.eps_up, p + "ln4", gain=self.post_gain))


class EG(torch.nn.Module):
    """forward(input_ids int [1,S], attention_mask int [1,S]) -> embedding [1,768] (L2-normalised).
    seq=None -> dynamic length (rope / window built from runtime S)."""

    def __init__(self, st, seq=None, maxpos=2048):
        super().__init__()
        bb = st[0].auto_model
        self.emb = bb.embed_tokens.weight  # raw table; Gemma scales by sqrt(H)
        self.emb_scale = float(bb.embed_tokens.embed_scale) if hasattr(bb.embed_tokens, "embed_scale") else math.sqrt(H)
        self.layers = torch.nn.ModuleList([Layer(L, i) for i, L in enumerate(bb.layers)])
        self.fn = bb.norm.weight; self.eps = bb.norm.eps; self.eps_res = self.eps
        self.d1, self.d2 = st[2].linear, st[3].linear
        self.seq = seq
        n = seq or maxpos
        gc, gs = rope(1_000_000.0, n); lc, ls = rope(10_000.0, n)
        for nm, v in (("gc", gc), ("gs", gs), ("lc", lc), ("ls", ls)):
            self.register_buffer(nm, v, persistent=False)
        if seq:
            pos = torch.arange(seq)
            self.register_buffer("win", ((pos[:, None] - pos[None, :]).abs() >= SLIDING_WINDOW).float() * -10000.0,
                                 persistent=False)

    def forward(self, input_ids, attention_mask):
        h = t("embed", F.embedding(input_ids.long(), self.emb) * self.emb_scale)
        am = attention_mask.float()
        pad = (1.0 - am)[:, None, None, :] * -10000.0
        S = input_ids.shape[1]
        if self.seq:
            win, gc, gs, lc, ls = self.win, self.gc, self.gs, self.lc, self.ls
        else:
            pos = torch.arange(S, dtype=torch.float32)
            win = ((pos[:, None] - pos[None, :]).abs() >= SLIDING_WINDOW).float() * -10000.0
            gc, gs, lc, ls = self.gc[:S], self.gs[:S], self.lc[:S], self.ls[:S]
        smask = pad + win[None, None]
        local = None
        if LOCAL_BQ and self.seq and self.seq % LOCAL_BQ == 0 and self.seq >= 1024:
            Bq = LOCAL_BQ; nb = S // Bq; nw = 1 + 512 // Bq; W = Bq + 512
            i = torch.arange(Bq)[:, None]; j = torch.arange(W)[None, :]
            wm = ((j - 256 - i).abs() >= SLIDING_WINDOW).float() * -10000.0            # [Bq, W], same every block
            kp = F.pad((1.0 - am) * -10000.0, (256, 256), value=-10000.0).reshape(1, nb + nw - 1, Bq)
            kpw = torch.cat([kp[:, j_:j_ + nb] for j_ in range(nw)], 2)                  # [1, nb, W] key pad/edge
            local = (Bq, S, wm[None, None] + kpw[:, :, None, :])                         # [1, nb, Bq, W]
        for L, typ in list(zip(self.layers, LAYER_TYPES))[:NLAYERS]:
            if typ == "sliding_attention":
                h = L(h, lc, ls, smask, local)
            else:
                h = L(h, gc, gs, pad)
        h = rms(h, self.fn, self.eps_res, "final", RC)
        m = am[:, :, None]
        pooled = t("pooled", (h * (m / m.sum(1, keepdim=True).clamp(min=1.0))).sum(1))  # divide before sum: fp16-safe
        e = self.d2(self.d1(pooled))
        return F.normalize(e, p=2.0, dim=1)


@torch.no_grad()
def fold_scales(model, alpha=1.0, beta=1.0, beta_v=1.0):
    """Exact rescaling for fp16 range (norm eps scaled by the square of the fold, so it is exact incl. eps).
    alpha: residual stream scale. beta: up_proj scale, a float or a per-layer list (up -> gelu*up -> down ->
    post_feedforward_layernorm, which is scale-invariant once its eps is scaled by beta^2)."""
    model.emb_scale *= alpha
    model.eps_res = model.eps * alpha * alpha
    betas = beta if isinstance(beta, (list, tuple)) else [beta] * len(model.layers)
    bvs = beta_v if isinstance(beta_v, (list, tuple)) else [beta_v] * len(model.layers)
    for L, bv in zip(model.layers, bvs):  # v -> softmax@v -> o_proj -> post_attention_layernorm
        L.v.weight.mul_(bv); L.eps_v = L.eps * bv * bv
    for L, b in zip(model.layers, betas):
        L.post_gain = alpha
        L.eps_res = L.eps * alpha * alpha
        L.u.weight.mul_(b)
        L.eps_up = L.eps * b * b
    return model


@torch.no_grad()
def calib_beta(st, target=32.0, n=12, key="gu"):
    """per-layer power-of-two up_proj scale so max|gelu(gate)*up| ~ target on calibration chunks
    (corpus chunks 100..100+n, disjoint from the 50-chunk fidelity set, plus the first 3 queries, which are in it)."""
    global STATS
    m = EG(st).eval(); tk = st.tokenizer; C = corpus(); STATS = {}
    for d in C["embed"][100:100 + n] + C["queries"][:3]:
        e = tk(DP + d, return_tensors="pt"); m(e["input_ids"], e["attention_mask"])
    b = [2.0 ** round(math.log2(target / STATS[f"L{i}.{key}"])) for i in range(len(m.layers))]
    STATS = None
    return b


def load_st():
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(MODEL, device="cpu", model_kwargs={"attn_implementation": "eager"})
    st.max_seq_length = 2048
    st.eval()
    return st


def corpus():
    import json
    here = os.path.dirname(os.path.abspath(__file__))
    return json.load(open(os.path.join(here, "..", "data", "corpus.json")))


def fid_texts(C=None):
    C = C or corpus()
    return [DP + d for d in C["embed"][:50]] + [QP + q for q in C["queries"]]


class EGX(EG):
    """Flexible-shape variant with NO shape-dependent ops in the graph: rope tables and the sliding-window mask
    are model inputs computed by the client (ext_inputs()). forward(input_ids, attention_mask, lcos, lsin, gcos,
    gsin, smask) with lcos..gsin [S,256] and smask [1,1,S,S] additive (window + padding)."""

    def forward(self, input_ids, attention_mask, lcos, lsin, gcos, gsin, smask):
        h = t("embed", F.embedding(input_ids.long(), self.emb) * self.emb_scale)
        am = attention_mask.float()
        pad = (1.0 - am)[:, None, None, :] * -10000.0
        for L, typ in list(zip(self.layers, LAYER_TYPES))[:NLAYERS]:
            h = L(h, lcos, lsin, smask) if typ == "sliding_attention" else L(h, gcos, gsin, pad)
        h = rms(h, self.fn, self.eps_res, "final", RC)
        m = am[:, :, None]
        pooled = (h * (m / m.sum(1, keepdim=True).clamp(min=1.0))).sum(1)
        return F.normalize(self.d2(self.d1(pooled)), p=2.0, dim=1)


def ext_inputs(n_real, L):
    """numpy inputs for EGX at padded length L with n_real real tokens."""
    import numpy as np
    gc, gs = rope(1_000_000.0, L); lc, ls = rope(10_000.0, L)
    pos = np.arange(L)
    win = (np.abs(pos[:, None] - pos[None, :]) >= SLIDING_WINDOW).astype(np.float32) * -10000.0
    pad = np.zeros(L, np.float32); pad[n_real:] = -10000.0
    sm = (win + pad[None, :])[None, None].astype(np.float32)
    return {"lcos": lc.numpy(), "lsin": ls.numpy(), "gcos": gc.numpy(), "gsin": gs.numpy(), "smask": sm}
