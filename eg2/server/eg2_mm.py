"""EmbeddingGemma 2 multimodal runtime pieces for the ANE server: numpy + Pillow + tokenizers only (no torch).

Text: identical to the text build (client gathers raw fp16 rows of embed_tokens; the bucket multiplies by sqrt(512)).
Image: Pillow decode -> RGB (alpha on white) -> bicubic resize to the processor's aspect-preserving size (multiples of
48 px, <= 2520 16x16 patches) -> patches in pool-group order padded to 2520 + client-side 2-D RoPE / position
embeddings -> vision package -> soft tokens [n,512] -> inserted at the <|image|> slots as soft/sqrt(512), so the text
bucket's own sqrt(512) scaling reproduces HF's unscaled merge. See vision/eg2_vision.py for the derivation.
"""
import io, math
import numpy as np

PATCH, POOL, NMAX, D, TEXT_H = 16, 3, 2520, 768, 512
BOI_S, IMG_S, EOI_S = "<|image>", "<|image|>", "<image|>"
IMG_ID = 258880
INV_FREQ = (1.0 / (100.0 ** (np.arange(0, 32, 2, dtype=np.float32) / 32))).astype(np.float32)   # 16
MAX_DECODE_PIXELS = 64_000_000     # refuse decompression bombs before decoding
# the only decoders Pillow may use: never EPS (which runs Ghostscript) or any other plugin
IMAGE_FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "BMP", "TIFF")


class ImageError(ValueError):
    pass


def target_size(h, w, patch=PATCH, max_patches=NMAX, k=POOL):
    """processing_embedding_gemma2.get_aspect_ratio_preserving_size, same arithmetic."""
    total_px = h * w; target_px = max_patches * patch ** 2
    f = math.sqrt(target_px / total_px); side = k * patch
    th = int(math.floor(f * h / side)) * side; tw = int(math.floor(f * w / side)) * side
    if th == 0 and tw == 0:
        raise ImageError("image would resize to 0x0")
    max_side = (max_patches // k ** 2) * side
    if th == 0:
        th = side; tw = min(int(math.floor(w / h)) * side, max_side)
    elif tw == 0:
        tw = side; th = min(int(math.floor(h / w)) * side, max_side)
    if th * tw > target_px:
        raise ImageError(f"resize {h}x{w} -> {th}x{tw} exceeds {max_patches} patches")
    return th, tw


def decode(data):
    """bytes -> PIL RGB image (transparency composited on white, as transformers' convert_to_rgb)."""
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(data), formats=IMAGE_FORMATS)
        if im.width * im.height > MAX_DECODE_PIXELS:
            raise ImageError(f"image is {im.width}x{im.height}; the limit is {MAX_DECODE_PIXELS} pixels")
        im.load()
    except ImageError:
        raise
    except Image.UnidentifiedImageError:
        raise ImageError(f"cannot decode image: not one of the accepted formats {', '.join(IMAGE_FORMATS)}") from None
    except Exception as e:  # noqa: BLE001 - any decoder failure is a client error
        raise ImageError(f"cannot decode image: {type(e).__name__}: {e}") from None
    if im.width < 1 or im.height < 1:
        raise ImageError("empty image")
    if "A" in im.getbands() or im.info.get("transparency") is not None:
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def resize_u8(im, backend="torch"):
    """PIL RGB -> uint8 [th, tw, 3] at the processor's target size (multiples of 48, <= 2520 patches).
    backend 'torch': torch uint8 bicubic antialias resize = what ST's default (torchvision) processor does, bit-exact.
    backend 'pil'  : PIL BICUBIC (transformers' PIL-backend recipe); up to 2/255 off on <0.3% of pixels. Per image in
                     the fp32 port that cost up to 4e-5 cosine (>= 0.99996); through the served ANE chain on the M4 mini,
                     mixed text+image inputs dropped to min 0.99985 with 'pil' vs 0.99994 with 'torch'. The published
                     fidelity figures assume 'torch'."""
    w, h = im.size
    th, tw = target_size(h, w)
    if (th, tw) == (h, w):
        a = np.asarray(im, dtype=np.uint8)
    elif backend == "torch":
        import torch, torch.nn.functional as F
        x = torch.from_numpy(np.array(im, dtype=np.uint8)).permute(2, 0, 1).contiguous()
        a = F.interpolate(x[None], size=(th, tw), mode="bicubic", antialias=True)[0].permute(1, 2, 0).numpy()
    else:
        from PIL import Image
        a = np.asarray(im.resize((tw, th), Image.Resampling.BICUBIC), dtype=np.uint8)
    return np.ascontiguousarray(a)


def patchify(a):
    """uint8 [H, W, 3] -> (patches fp32 [Hp*Wp, 768] row-major, pixel order (row, col, channel), 0..1; Hp; Wp)."""
    Hp, Wp = a.shape[0] // PATCH, a.shape[1] // PATCH
    x = a.astype(np.float32) * np.float32(1 / 255)   # rescale_factor 1/255 as a float32 multiply, as the processor
    p = x.reshape(Hp, PATCH, Wp, PATCH, 3).transpose(0, 2, 1, 3, 4).reshape(Hp * Wp, PATCH * PATCH * 3)
    return p, Hp, Wp


def preprocess(im, backend="torch"):
    """PIL RGB -> (patches, Hp, Wp)."""
    return patchify(resize_u8(im, backend))


def group_order(Hp, Wp):
    return np.arange(Hp * Wp).reshape(Hp // POOL, POOL, Wp // POOL, POOL).transpose(0, 2, 1, 3).reshape(-1)


def fill_vision(buf, b, patches, Hp, Wp, pos_table):
    """write one image into slot b of the persistent fp16 input buffers (pool-group order, padded). Returns n soft tokens.
    pos_table: [2, 10240, 768] fp32 (bf16 values; fp16 would flush the small ones) (x table, y table)."""
    n = Hp * Wp
    o = group_order(Hp, Wp)
    gx = (np.arange(n) % Wp)[o]; gy = (np.arange(n) // Wp)[o]
    buf["pixels"][b, :n] = patches[o]; buf["pixels"][b, n:] = 0
    buf["pos"][b, :n] = pos_table[0][gx].astype(np.float32) + pos_table[1][gy].astype(np.float32); buf["pos"][b, n:] = 0
    fx = gx[:, None].astype(np.float32) * INV_FREQ; fy = gy[:, None].astype(np.float32) * INV_FREQ
    ang = np.concatenate([fx, fx, fy, fy], 1)
    buf["cos"][b, :n] = np.cos(ang); buf["sin"][b, :n] = np.sin(ang)
    pad = np.concatenate([np.full(16, -1.0, np.float32) * INV_FREQ] * 2 * 2)   # HF uses position -1 for padding rows
    buf["cos"][b, n:] = np.cos(pad); buf["sin"][b, n:] = np.sin(pad)
    buf["mask"][b, :n] = 1; buf["mask"][b, n:] = 0
    return n // (POOL * POOL)


def new_vision_buffers(B=1):
    return {"pixels": np.zeros((B, NMAX, 768), np.float16), "pos": np.zeros((B, NMAX, 768), np.float16),
            "cos": np.zeros((B, NMAX, 64), np.float16), "sin": np.zeros((B, NMAX, 64), np.float16),
            "mask": np.zeros((B, NMAX), np.int32)}


def render(parts, ntoks):
    """parts: [("text", str) | ("image", any)] in order -> the string ST's chat template renders, with each image
    expanded to <|image>{<|image|> * n}<image|>. The tokenizer adds <bos> ... <eos>."""
    out, it = [], iter(ntoks)
    for kind, val in parts:
        out.append(val if kind == "text" else BOI_S + IMG_S * next(it) + EOI_S)
    return "".join(out)


def sequence_embeds(ids, softs, table, out):
    """fill out[:len(ids)] (fp16 [S,512] buffer row view) with raw table rows; image slots get soft / sqrt(512)."""
    ids = np.asarray(ids)
    n = len(ids)
    out[:n] = table[ids]
    pos = np.nonzero(ids == IMG_ID)[0]
    if len(pos):
        sv = np.concatenate(softs, 0) if len(softs) > 1 else softs[0]
        if len(sv) != len(pos):
            raise ValueError(f"{len(pos)} image slots vs {len(sv)} soft tokens")
        out[pos] = sv.astype(np.float32) / np.float32(math.sqrt(TEXT_H))
    out[n:] = 0
    return n


def vision_paths(spec):
    """'a.mlmodelc' -> [a]; 'a.mlmodelc,b.mlmodelc,...' (stage packages in layer order) -> list."""
    return [p for p in spec.split(",") if p]


def run_vision(models, buf, n, between=None):
    """run the vision package (one model) or the stage chain (several) on slot 0 of buf; returns soft [n,512] fp32.
    between(): called before every stage after the first (the server's yield point for text queries)."""
    if len(models) == 1:
        return np.array(models[0].predict(buf)["soft"][0, :n], np.float32)
    rope = {"cos": buf["cos"], "sin": buf["sin"], "mask": buf["mask"]}
    h = models[0].predict({"pixels": buf["pixels"], "pos": buf["pos"], **rope})["h_out"]
    for m in models[1:]:
        if between is not None:
            between()
        if "h" not in buf:
            buf["h"] = np.zeros(h.shape, np.float16)   # persistent (coremltools idle-free crash workaround)
        np.copyto(buf["h"], h)
        out = m.predict({"h": buf["h"], **rope})
        if "soft" in out:
            return np.array(out["soft"][0, :n], np.float32)
        h = out["h_out"]
    raise ValueError("the last stage has no 'soft' output")
