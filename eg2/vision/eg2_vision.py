"""EmbeddingGemma 2 (google/embeddinggemma-2 @914f7f89) IMAGE path, re-implemented for Core ML / ANE conversion.

Mirrors transformers 5.24.1:
  gemma4/image_processing_gemma4.py (Gemma4ImageProcessor, torchvision backend; the PIL backend is the same recipe)
  gemma4/modeling_gemma4.py           (Gemma4VisionModel: patch embedder, encoder, pooler; standardize=False)
  embedding_gemma2/modeling_embedding_gemma2.py (EmbeddingGemma2MultimodalEmbedder = embed_vision; soft-token merge)
  embedding_gemma2/processing_embedding_gemma2.py (aspect-preserving resize, placeholder expansion)

Preprocess: RGB (alpha composited on white) -> bicubic antialiased resize to (Hp*16, Wp*16) with Hp, Wp multiples of 3
  and Hp*Wp <= 2520 (= 280 soft tokens * 3^2) -> /255 -> 16x16 patches, flattened (row, col, channel) -> 768.
Vision tower (16 layers, d 768, 12 heads x 64, MLP 3072, GELU-tanh, RMSNorm eps 1e-6, Gemma-4 'w direct' norm):
  h = input_proj(2*px - 1) + pos_x[x] + pos_y[y]  (padding rows: pos 0)
  per layer: h += post_attn_norm(attn(in_norm(h))); h += post_ff_norm(down(gelu(gate(x)) * up(x))), x = pre_ff_norm(h)
     attn: q/k RMSNorm with weight, v RMSNorm without; 2-D RoPE theta 100: head dims [0:32] rotate by x, [32:64] by y
     (rotate_half inside each 32-dim half, 16 freqs each); scaling 1.0; bidirectional, padding keys masked.
  NO final norm. pooler: zero padding rows, average each 3x3 patch block -> <= 280 tokens, * sqrt(768), drop padding.
embed_vision: RMSNorm without weight (eps 1e-6) -> Linear 768 -> 512. The result is inserted AS IS into
  inputs_embeds at the <|image|> positions (text tokens are embed*sqrt(512); soft tokens are NOT scaled), and the text
  model's projection-only PLE then reads those soft tokens like any other input embedding. No special attention mask
  for image tokens (bidirectional everywhere, sliding |q-k| <= 512 on sliding layers), positions are plain 0..S-1.

ANE graph (VisionANE): fixed N = 2520 patches in POOL-GROUP ORDER (the 9 patches of each 3x3 block adjacent, blocks
  row-major), so pooling is a reshape + mean. Attention is permutation-equivariant given per-patch RoPE / position
  embeddings, so this is exact. Inputs: pixels [1,N,768] (0..1), pos [1,N,768] (client-gathered x+y position embedding,
  0 for padding), cos/sin [1,N,64] (client-computed 2-D RoPE), mask [1,N] int (1 valid). Output: soft [1,280,512].
"""
import math, os, sys
import numpy as np, torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # eg2/
sys.path.insert(0, os.path.join(ROOT, "bench"))
import eg2_ane as E                                # text graph + stats helpers (t, rms, gelu)

VFILE = os.path.join(ROOT, "weights", "eg2-vision.safetensors")
D, NHV, HDV, NLV, FF = 768, 12, 64, 16, 3072
PATCH, POOL, MAXTOK = 16, 3, 280
NMAX = MAXTOK * POOL * POOL                        # 2520
TEXT_H = 512
BOI, IMG, EOI = 255999, 258880, 258882
BOI_S, IMG_S, EOI_S = "<|image>", "<|image|>", "<image|>"
VNLAYERS = 16


# ---------------------------------------------------------------- preprocessing (numpy / PIL; torchvision optional)
def target_size(h, w, patch=PATCH, max_patches=NMAX, k=POOL):
    """get_aspect_ratio_preserving_size (processing_embedding_gemma2.py), verbatim logic."""
    total_px = h * w; target_px = max_patches * patch ** 2
    f = math.sqrt(target_px / total_px)
    side = k * patch
    th = int(math.floor(f * h / side)) * side; tw = int(math.floor(f * w / side)) * side
    if th == 0 and tw == 0:
        raise ValueError("image resizes to 0x0")
    max_side = (max_patches // k ** 2) * side
    if th == 0:
        th = side; tw = min(int(math.floor(w / h)) * side, max_side)
    elif tw == 0:
        tw = side; th = min(int(math.floor(h / w)) * side, max_side)
    if th * tw > target_px:
        raise ValueError(f"resize {h}x{w} -> {th}x{tw} exceeds {max_patches} patches")
    return th, tw


def to_rgb(im):
    """transformers convert_to_rgb for PIL: composite any transparency onto white, else convert('RGB')."""
    from PIL import Image
    if "A" in im.getbands() or im.info.get("transparency") is not None:
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def resize_rgb(im, backend="pil"):
    """-> uint8 HxWx3 at the target size. backend 'pil' (PIL BICUBIC, the PIL-backend processor) or 'torch'
    (torchvision bicubic antialias on uint8, the default torchvision-backend processor ST uses)."""
    im = to_rgb(im)
    w, h = im.size
    th, tw = target_size(h, w)
    if backend == "torch":
        # torchvision's uint8 bicubic antialias resize is this aten kernel: F.interpolate on uint8 is bit-identical
        # (checked on all 21 test images), so torchvision itself is not needed
        x = torch.from_numpy(np.array(im)).permute(2, 0, 1).contiguous()
        if (th, tw) != (h, w):
            x = F.interpolate(x[None], size=(th, tw), mode="bicubic", antialias=True)[0]
        return x.permute(1, 2, 0).numpy()
    from PIL import Image
    if (th, tw) != (h, w):
        im = im.resize((tw, th), Image.Resampling.BICUBIC)
    return np.asarray(im)


def patchify(a):
    """uint8 HxWx3 -> (patches [Hp*Wp, 768] float32 in 0..1, positions [Hp*Wp, 2] int (x, y), Hp, Wp); row-major
    patch order and (row, col, channel) pixel order, as convert_image_to_patches."""
    H, W, _ = a.shape; Hp, Wp = H // PATCH, W // PATCH
    x = a.astype(np.float32) * np.float32(1 / 255)   # rescale_factor 0.00392156862745098 (float32 multiply)
    p = x.reshape(Hp, PATCH, Wp, PATCH, 3).transpose(0, 2, 1, 3, 4).reshape(Hp * Wp, PATCH * PATCH * 3)
    gx, gy = np.meshgrid(np.arange(Wp), np.arange(Hp), indexing="xy")
    pos = np.stack([gx, gy], -1).reshape(-1, 2)
    return p, pos, Hp, Wp


def preprocess(im, backend="pil"):
    return patchify(resize_rgb(im, backend))


def group_order(Hp, Wp):
    """permutation of row-major patch indices into pool-group order (3x3 blocks adjacent, blocks row-major)."""
    idx = np.arange(Hp * Wp).reshape(Hp // POOL, POOL, Wp // POOL, POOL).transpose(0, 2, 1, 3).reshape(-1)
    return idx


# ---------------------------------------------------------------- weights
def load_weights():
    from safetensors.torch import load_file
    return {k: v.float() for k, v in load_file(VFILE).items()}


def rope_inv_freq():
    sd = HDV // 2   # 32
    return 1.0 / (100.0 ** (torch.arange(0, sd, 2, dtype=torch.float32) / sd))   # 16


def rope_cos_sin(pos):
    """pos int [N,2] (x, y; -1 = padding, as HF computes it) -> cos, sin [N,64] laid out [x16,x16,y16,y16]."""
    p = torch.as_tensor(pos).float()
    f = p[..., None] * rope_inv_freq()          # [N,2,16]
    c, s = f.cos(), f.sin()
    cat = lambda z: torch.cat([z[:, 0], z[:, 0], z[:, 1], z[:, 1]], -1)
    return cat(c), cat(s)


def pos_embed(W, pos):
    """x/y position embedding sum, 0 at padding (pos -1). pos int [N,2] -> [N,768] fp32."""
    p = torch.as_tensor(pos).long()
    pad = (p == -1).all(-1)
    c = p.clamp(min=0)
    tbl = W["vision_tower.patch_embedder.position_embedding_table"]
    e = tbl[0][c[:, 0]] + tbl[1][c[:, 1]]
    return torch.where(pad[:, None], torch.zeros_like(e), e)


def rot32(x):
    """multidimensional rope rotate: rotate_half within each 32-dim half of head_dim 64."""
    a, b = x[..., :32], x[..., 32:]
    rh = lambda z: torch.cat((-z[..., 16:], z[..., :16]), -1)
    return torch.cat((rh(a), rh(b)), -1)


def lin(w):
    m = torch.nn.Linear(w.shape[1], w.shape[0], bias=False)
    m.weight.data = w.clone()
    return m


class VLayer(torch.nn.Module):
    def __init__(self, W, i):
        super().__init__()
        p = f"vision_tower.encoder.layers.{i}."
        self.i = i
        self.q, self.k, self.v, self.o = (lin(W[p + f"self_attn.{n}_proj.linear.weight"]) for n in "qkvo")
        self.qn = W[p + "self_attn.q_norm.weight"]; self.kn = W[p + "self_attn.k_norm.weight"]
        self.ln1 = W[p + "input_layernorm.weight"]; self.ln2 = W[p + "post_attention_layernorm.weight"]
        self.ln3 = W[p + "pre_feedforward_layernorm.weight"]; self.ln4 = W[p + "post_feedforward_layernorm.weight"]
        self.g, self.u, self.d = (lin(W[p + f"mlp.{n}_proj.linear.weight"]) for n in ("gate", "up", "down"))
        self.eps = 1e-6; self.eps_res = 1e-6; self.eps_up = 1e-6; self.post_gain = 1.0

    def forward(self, h, cos, sin, mask):
        P = f"V{self.i}."
        B, N = h.shape[0], h.shape[1]
        x = E.rms(h, self.ln1, self.eps_res, P + "ln1", E.RC)
        q = E.t(P + "q", self.q(x)).view(B, N, NHV, HDV)
        k = E.t(P + "k", self.k(x)).view(B, N, NHV, HDV)
        v = E.t(P + "v", self.v(x)).view(B, N, NHV, HDV)
        q = E.rms(q, self.qn, self.eps, P + "qn"); k = E.rms(k, self.kn, self.eps, P + "kn"); v = E.rms(v, None, self.eps, P + "vn")
        q = q * cos + rot32(q) * sin
        k = k * cos + rot32(k) * sin
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        s = E.t(P + "scores", torch.matmul(q, k.transpose(-1, -2)))   # scaling 1.0
        w = torch.softmax(s + mask, -1)
        c = torch.matmul(w, v).transpose(1, 2).reshape(B, N, NHV * HDV)
        ao = E.t(P + "o", self.o(c))
        h = E.t(P + "res1", h + E.rms(ao, self.ln2 * self.post_gain, self.eps, P + "ln2"))
        x = E.rms(h, self.ln3, self.eps_res, P + "ln3", E.RC)
        g = E.t(P + "gate", self.g(x)); u = E.t(P + "up", self.u(x))
        m = E.t(P + "gu", E.gelu(g) * u)
        do = E.t(P + "down", self.d(m))
        h = E.t(P + "res2", h + E.rms(do, self.ln4 * self.post_gain, self.eps_up, P + "ln4"))
        return h


class VisionANE(torch.nn.Module):
    """forward(pixels [B,N,768] 0..1, pos [B,N,768], cos [B,N,64], sin [B,N,64], mask int [B,N]) -> soft [B,N/9,512].
    Patches must be in pool-group order. N = NMAX for the ANE bucket; any multiple of 9 for the fp32 checks."""

    def __init__(self, W, N=NMAX, B=1):
        super().__init__()
        self.N, self.B = N, B
        self.inp = lin(W["vision_tower.patch_embedder.input_proj.weight"])
        self.layers = torch.nn.ModuleList([VLayer(W, i) for i in range(NLV)])
        self.proj = lin(W["embed_vision.embedding_projection.weight"])
        self.eps_emb = 1e-6
        self.alpha = 1.0          # residual-stream scale fold (exact): see fold()
        self.pool_scale = math.sqrt(D)   # sqrt(768) as HF; fold() may move it into the eps of the following norm

    def forward(self, pixels, pos, cos, sin, mask):
        N, B = self.N, self.B
        h = E.t("vembed", (self.inp(pixels * 2.0 - 1.0) + pos) * self.alpha)
        am = mask.float()
        km = ((1.0 - am) * -10000.0)[:, None, None, :]
        c4 = cos[:, :, None, :]; s4 = sin[:, :, None, :]
        for L in self.layers[:VNLAYERS]:
            h = L(h, c4, s4, km)
        h = h * am[:, :, None]                                      # pooler: zero padding rows
        pooled = E.t("vpool", h.view(B, N // 9, 9, D).mean(2))    # 3x3 average (pool-group order)
        x = pooled * self.pool_scale
        xn = E.rms(x, None, self.eps_emb, "vembnorm")
        return E.t("vsoft", self.proj(xn))


class VisionStage(torch.nn.Module):
    """Layers [lo, hi) of VisionANE as its own package, so a long vision predict can be split into short ANE calls
    (a text predict waits at most one stage). First stage: forward(pixels, pos, cos, sin, mask) -> h; others:
    forward(h, cos, sin, mask) -> h; the last stage (hi == 16) also pools + embed_vision -> soft. Exact: the stage
    boundary only round-trips h through fp16, which is what the ANE stores between layers anyway."""

    def __init__(self, full, lo, hi):
        super().__init__()
        self.full, self.lo, self.hi = full, lo, hi
        self.layers = torch.nn.ModuleList(full.layers[lo:hi])

    def forward(self, *xs):
        f = self.full; N, B = f.N, f.B
        if self.lo == 0:
            pixels, pos, cos, sin, mask = xs
            h = (f.inp(pixels * 2.0 - 1.0) + pos) * f.alpha
        else:
            h, cos, sin, mask = xs
        am = mask.float()
        km = ((1.0 - am) * -10000.0)[:, None, None, :]
        c4 = cos[:, :, None, :]; s4 = sin[:, :, None, :]
        for L in self.layers:
            h = L(h, c4, s4, km)
        if self.hi < NLV:
            return h
        h = h * am[:, :, None]
        pooled = h.view(B, N // 9, 9, D).mean(2)
        return f.proj(E.rms(pooled * f.pool_scale, None, f.eps_emb, "vembnorm"))


@torch.no_grad()
def fold(m, alpha=1.0, pool="eps"):
    """exact folds: alpha scales the residual stream (input + post-norm gains; residual-reading norms eps*alpha^2).
    pool='eps' drops the sqrt(768)*... scale before the weightless embed norm and moves it into eps (eps / s^2)."""
    m.alpha = alpha
    for L in m.layers:
        L.post_gain = alpha; L.eps_res = L.eps * alpha * alpha
    s = math.sqrt(D) / alpha
    if pool == "eps":
        m.pool_scale = 1.0; m.eps_emb = 1e-6 / (s * s)
    else:
        m.pool_scale = s
    return m


# ---------------------------------------------------------------- client-side assembly
def vision_inputs(W, patches, pos, Hp, Wp, N=NMAX):
    """row-major processor output -> pool-group-ordered, padded ANE inputs (numpy fp32) + number of soft tokens."""
    n = Hp * Wp
    if n > N or n % 9:
        raise ValueError(f"{n} patches does not fit bucket {N}")
    o = group_order(Hp, Wp)
    px = np.zeros((1, N, 768), np.float32); px[0, :n] = patches[o]
    pp = np.full((N, 2), -1, np.int64); pp[:n] = pos[o]
    pe = np.zeros((1, N, 768), np.float32); pe[0] = pos_embed(W, pp).numpy()
    c, s = rope_cos_sin(pp)
    mk = np.zeros((1, N), np.int32); mk[0, :n] = 1
    return {"pixels": px, "pos": pe, "cos": c.numpy()[None], "sin": s.numpy()[None], "mask": mk}, n // 9


def render(parts, prompt, ntoks):
    """ST message path, rendered: prompt (system) + parts in order; each image -> <|image>{<|image|>*n}<image|>.
    ntoks: soft-token count per image, in order. The tokenizer adds <bos> ... <eos>."""
    out = prompt or ""
    it = iter(ntoks)
    for kind, val in parts:
        out += val if kind == "text" else BOI_S + IMG_S * next(it) + EOI_S
    return out


def sequence_embeds(ids, softs, table, text_scale=None):
    """ids list[int]; softs list of [n_i,512] arrays (in order); table [V,512] raw rows (fp16 OK).
    Returns raw-row embeds [S,512] float32 for the text package (which multiplies by sqrt(512)): image positions get
    soft / sqrt(512) so that the package's scaling yields the soft token unscaled, as HF's merge."""
    ids = np.asarray(ids)
    e = np.asarray(table[ids], dtype=np.float32)
    pos = np.nonzero(ids == IMG)[0]
    sv = np.concatenate(softs, 0) if softs else np.zeros((0, TEXT_H), np.float32)
    if len(pos) != len(sv):
        raise ValueError(f"{len(pos)} image tokens vs {len(sv)} soft tokens")
    e[pos] = sv / (text_scale or math.sqrt(TEXT_H))
    return e
