# embeddinggemma-ane

Run [EmbeddingGemma-300M](https://ai.google.dev/gemma/docs/embeddinggemma) on the Apple Neural Engine (ANE) for inputs of up to 1,536 tokens, in fp16, with vectors that stay within cosine 0.99987 of the fp32 model.

The build is a set of fixed-length Core ML models ("buckets"). A small router pads each input to the smallest bucket that fits and passes an attention mask. Three graph rewrites stop the ANE from losing precision. Each one is exact in real arithmetic.

This repo has the conversion and benchmark scripts, and a small OpenAI-compatible embeddings server ([Server](#server)). It contains **no weights and no converted models**: you download the weights yourself (EmbeddingGemma-300M under the Gemma terms, see [Licence](#licence); EmbeddingGemma 2 under Apache 2.0, see [`eg2/README.md`](eg2/README.md#licence)) and build the models locally.

## EmbeddingGemma 2

[`eg2/`](eg2/README.md) applies the same approach to [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2), for text, images and mixed text+image inputs, with its own server. In short, on the M4 Pro below:
- **Text:** 15 buckets up to 4,096 tokens. Fidelity to fp32 is chunks min 0.999995 and queries min 0.999993 (llama.cpp b12774 Q8_0: 0.999889 / 0.999947). Throughput is 13,764 tok/s on the first 64 chunks, against 10,763 for llama.cpp Q8_0, and a query takes 3.35 ms. The only fp16 fix needed is the written-out GELU.
- **An ANE fault, worked around:** with transformers' attention form (the single key/value head repeated to 4 query heads) the 2,048-token bucket was wrong on the ANE (chunks min 0.956) while correct on the CPU and GPU. An exact multi-query fold of the full-attention layers fixes it at the same speed, with a standalone repro in `eg2/repro/` (reported as apple/coremltools#2931). Every bucket is still validated on the ANE at build time, and the server loads only buckets marked as built with the fold.
- **Images:** the vision tower runs on the ANE as 4 stage packages at 0.42 s per image, with fidelity min 0.999947 (images with the document prompt) and 0.999936 (mixed). Text queries wait about 49 ms (p50) while images are being embedded; vision on the GPU avoids that at the cost of GPU time and memory.

To just run it as an embeddings server for an agent's memory, follow [Quick start: just the server](eg2/README.md#quick-start-just-the-server). See [`eg2/README.md`](eg2/README.md) for the results, commands, API and known issues.

## Results

All numbers come from the same benchmark text: 256 Markdown chunks of 326–1,306 tokens (`data/corpus.json`) and 10 short queries. The chunks are word windows from the qmd docs and npm package READMEs (`data/THIRD_PARTY.md`). Tokens per second count real tokens only, so padding is a cost inside these numbers, not added to them.

Fidelity is the cosine between a path's vector and sentence-transformers fp32 on the CPU. It is measured on 60 texts: the first 50 chunks (29 of them over 512 tokens) and the 10 queries.

### MacBook Pro, Apple M4 Pro, 24 GB, macOS 27.2 (2026-11-29)

ANE: 10 buckets (64, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1536) in one multifunction package, on `CPU_AND_NE`. llama.cpp: release b12774, `embeddinggemma-300M-Q8_0.gguf` from `ggml-org/embeddinggemma-300M-GGUF`, Metal, on the same machine.

| | ANE, 10 buckets | llama.cpp b12774 Q8_0 |
|---|---|---|
| first 64 chunks, one at a time (38,070 tokens) | **20,467 tok/s** (34.4 chunks/s), padding +11% | 16,804 tok/s (28.2 chunks/s) |
| all 256 chunks (166,535 tokens) | **19,504 tok/s** (30.0 chunks/s), padding +10% | 16,777 tok/s (25.8 chunks/s) |
| one query, median / p90 | **2.37 / 2.44 ms** (in-process) | 4.21 / 4.39 ms (includes ≈1 ms of localhost HTTP) |
| fidelity: chunks min / mean | **0.999872 / 0.999976** | 0.999609 / 0.999740 |
| fidelity: chunks over 512 tokens, min | **0.999872** | 0.999609 |
| fidelity: queries min | **0.999989** | 0.999904 |
| peak RSS | 1.94 GB (process tree) | 0.48 GB (server) |
| GPU utilisation | mean 0.0%, max 1% | mean 78.8% (second run, with the sampler) |

On this machine the ANE is 16–22% faster than llama.cpp Q8_0 run 1 (21–27% vs run 2). The second llama.cpp run, with the GPU sampler, gave 16,097 / 16,175 tok/s and 4.15 ms.

Commands (from the repo root, after [Reproduce](#reproduce) steps 1–4):

```sh
# ANE (builds pkg/eg-mf10.mlpackage from pkg/b/ on first use)
bench/run_mf10.sh CPU_AND_NE mf10-NE

# llama.cpp: llama-server --embedding -c 2048 -b 2048 -ub 2048 -np 1, one text per HTTP request
bench/lcpp_serve.sh lcpp-q8
bench/gpu_sample.sh results/lcpp-q8-2.gpu bench/lcpp_serve.sh lcpp-q8-2
```

The same ANE package on the other compute units shows why `CPU_AND_NE` has to be set explicitly:

| compute units | first 64 chunks | query median | chunks min / queries min | peak RSS | GPU |
|---|---|---|---|---|---|
| `CPU_AND_NE` | 20,467 tok/s | 2.37 ms | 0.999872 / 0.999989 | 1.94 GB | max 1% |
| `CPU_ONLY` | 10,396 tok/s | 7.04 ms | 0.999882 / 0.999926 | 2.37 GB | 0% |
| `CPU_AND_GPU` | 18,427 tok/s | 6.89 ms | 0.999988 / 0.999995 | **12.29 GB** | peaks 98% |
| `ALL` | 17,243 tok/s | 6.98 ms | 0.999885 / 0.999995 | **14.84 GB** | peaks 98% |

Command: `bench/run_mf10.sh <CU> mf10-<CU> --sets=fid,first64,query`.

Latency of a single full-length input per bucket (`bench/guard.sh blat-NE venv/bin/python bench/bucket_lat.py CPU_AND_NE pkg/b/eg-64.mlpackage:64 pkg/b/eg-512.mlpackage:512 pkg/b/eg-768.mlpackage:768 pkg/b/eg-1024.mlpackage:1024 pkg/b/eg-1536.mlpackage:1536 pkg/b/eg-2048.mlpackage:2048`, median of 15):

| bucket (tokens) | 64 | 512 | 768 | 1024 | 1536 | 2048 |
|---|---|---|---|---|---|---|
| ms | 2.34 | 20.27 | 35.20 | 53.58 | 94.43 | 145.59 |
| tok/s at a full bucket | 27,345 | 25,261 | 21,817 | 19,113 | 16,265 | 14,067 |

### Mac mini, Apple M4, 16 GB, macOS 27.2 (26B123) (2026-11-30)

ANE: the 10 per-bucket compiled models (`pkg/c/*.mlmodelc`), built on the MacBook and copied over unchanged. llama.cpp: the same b12774 build and the same GGUF (identical sha256), measured on the mini earlier.

| | ANE, 10 buckets, `CPU_AND_NE` | llama.cpp b12774 Q8_0 |
|---|---|---|
| first 64 chunks, one at a time | **19,458 tok/s** (32.7 chunks/s), padding +11% | 8,879 tok/s (14.9 chunks/s) |
| all 256 chunks | **18,626 tok/s** (28.6 chunks/s), padding +10% | – |
| one query, median / p90 | **3.70 / 3.76 ms** (in-process) | 6.2 / 8.4 ms (includes ≈1 ms of localhost HTTP) |
| fidelity: chunks min, over 512 min, queries min | **0.999872, 0.999872, 0.999989** (identical to the MacBook) | 0.999609, 0.999609, 0.999904 |
| peak RSS | 0.44 GB | 0.50 GB |
| GPU utilisation | mean 8.2%, max 9%; the idle baseline was 8.6% mean | – |

On this mini, the ANE build does 2.2× the throughput of llama.cpp b12774 Q8_0, and a query takes 40% less time. That ratio holds only for this mini and that llama.cpp build: on the M4 Pro, whose GPU is larger, the gap is 16–22% (vs llama.cpp run 1). ANE throughput on the mini is about 5% below the M4 Pro.

Commands:

```sh
bench/gpu_sample.sh results/mini-NE.gpu bench/guard_mini.sh mini-NE venv/bin/python bench/ane_bench.py CPU_AND_NE results/mini-NE pkg/c/eg-64.mlmodelc:64 pkg/c/eg-384.mlmodelc:384 pkg/c/eg-512.mlmodelc:512 pkg/c/eg-640.mlmodelc:640 pkg/c/eg-768.mlmodelc:768 pkg/c/eg-896.mlmodelc:896 pkg/c/eg-1024.mlmodelc:1024 pkg/c/eg-1152.mlmodelc:1152 pkg/c/eg-1280.mlmodelc:1280 pkg/c/eg-1536.mlmodelc:1536

# first load of all 10 buckets (ANE compile on this device), then again in a new process (cached)
bench/guard_mini.sh load1 venv/bin/python bench/load_sep.py CPU_AND_NE pkg/c 64,384,512,640,768,896,1024,1152,1280,1536
```

In zsh, write the model list out as above: an unquoted `$M` does not word-split there.

The llama.cpp figure on the mini came from an earlier client in the same study, not from `bench/lcpp_bench.py`: `llama-server -m models/embeddinggemma-300M-Q8_0.gguf --host 127.0.0.1 --port 18820 --embedding -c 2048 -b 2048 -ub 2048 -np 1`, the first 64 chunks one per request, best of two runs, then 20 single queries. Its fidelity numbers are from `bench/lcpp_bench.py` on the MacBook; the same Q8_0 fidelity check on the mini gave identical fidelity numbers.

## Limits

- **Fixed buckets only.** Inputs are padded to the next bucket, which costs +10–11% with 10 buckets and +21–22% with 5 (64/512/768/1024/1536). Anything over the largest bucket is an error (the server can truncate instead: `--truncate`). The default set stops at 1,536 tokens; `bench/convert.py pkg/b/eg-2048.mlpackage 2048` adds the model's 2,048-token maximum.
- **Flexible shapes fall back to the CPU.**
  - `EnumeratedShapes`: all 2,261 ops on the CPU, 797 tok/s.
  - `RangeDim`: the compute plan claims the ANE (2,255 ops), but only for the default shape. The speed is that of `CPU_ONLY`: 9,234 vs 9,246 tok/s.
- **Compute units must be `CPU_AND_NE`, explicitly.** `ALL` runs this model on the GPU at 7 ms a query and up to 14.8 GB RSS (table above).
- **The first load takes about 2 minutes.** The ANE compiles each bucket on first load: 113.7 s for all 10 on the mini (5–15 s per bucket), 139.7 s on the M4 Pro. After that a reload takes 0.47 s on the mini.
  - The system cache seems to hold a limited number of programs. On the M4 Pro, a second load took 30.6 s, because three of the ten buckets recompiled.
  - A multifunction `.mlmodelc` was never cached (121.6 s, then 132.6 s), so serve from per-bucket `.mlmodelc` files.
  - Loading an `.mlpackage` recompiles it into `$TMPDIR` every time. Killed runs leave ~600 MB copies there.
- **The server is one Python process with one model worker.** `server/ane_server.py` serves `/v1/embeddings`; its own limits are under [Server limits](#server-limits). `bench/ane_embed.py` is the same router as a small library and CLI.
- **Building needs a big machine.** Conversion peaks at 4.7–8.1 GB RSS and 22–40 s per bucket. Each fp16 bucket is 588–603 MB, and the 10 compiled buckets take 5.8 GB on disk. Build on one Mac and copy the `.mlmodelc` files to the target.
- **Not the same vectors as llama.cpp.** Against llama.cpp Q8_0, ANE vectors have cosine 0.99947 min / 0.99971 mean on chunks (queries 0.99989). Re-embed an index rather than mixing the two.
- **8-bit weights** (`convert.py ... --q8`) halve the size. Their chunks min is 0.998699, though, below llama.cpp Q8_0, so fp16 is the default.
- **Not measured:** power (`powermetrics` needs root), batched model calls (inputs are fixed at `(1, S)`; the server runs a request's inputs one by one), and any chip other than the M4 and M4 Pro.
- Tokenisation (0.37 ms per chunk with the HF tokenizer) is not included in the tok/s figures; it would cost about 1.2%.

## What loses precision on the ANE, and the fixes

A straight port of the model, in the style of the 128-token [erjigit17 port](https://huggingface.co/erjigit17/embeddinggemma-300m-ane-coreml), reaches only cosine 0.979 on the ANE against the same graph in fp32. The erjigit package itself gives NaN on CPU and GPU fp16: unscaled, the residual stream reaches 155k and overflows. With the fixes below, `CPU_AND_GPU` reaches 0.999997, so what remains is specific to the ANE. Two causes were isolated:

1. **Underflow in the late-layer MLP.** In layers 19–22, `gelu(gate) * up` peaks at about 0.5. The `down_proj` products then fall into fp16 subnormals, which the ANE appears to flush to zero.
2. **The ANE's native `gelu` op.** It is less accurate than the same function written out; `repro/` has a standalone measurement.

The fixes are exact in real arithmetic:

- **Fold a per-layer power-of-two scale β into `up_proj`.** The chain `gelu(gate) * up → down_proj → post_feedforward_layernorm` is scale-invariant once that norm's eps is scaled by β². β is calibrated so that max |gelu(gate) · up| lands near 128 (`calib_beta` in `bench/eg_ane.py`). The calibration texts are corpus chunks 100–111, which are not in the fidelity set, plus the first three queries, which are.
- **Scale the residual stream by α = 1/16.** Every reader of the residual stream is an RMSNorm. Scaling the embeddings and the post-norm gains by α therefore changes nothing, as long as those norms' eps is scaled by α². Unscaled, the stream reaches 155k, which overflows fp16 (max 65,504).
- **Write GELU-tanh out** as `0.5·x·(1 + tanh(0.79788·(x + 0.044715·x³)))` instead of using the `gelu` op. Write x³ as `x*x*x`. With `pow(x, 3)`, the coremltools pass `fuse_gelu_tanh_approximation` matches the pattern and puts the native `gelu` op back.

The table compares each graph on the ANE with the exact fp32 graph, on the same 128-token padded input. Numbers are from the original sweep (`diag-sweep-128.txt`, not included); `bench/diag_variants.txt` restates its flags, and `bench/diag_sweep.sh` re-runs them. Where the restated flags differ from what was run:
- The "residual ×1/16" row and the first-N-layers rows ran with no flags, on the defaults of the time; they are restated as `--beta 1 --gelu op`, which is what those defaults were (the β and explicit-GELU defaults came later).
- The sigmoid row ran as `--norm plain --rc 0.0078125 --gelu sigmoid` with no `--beta` flag. It is restated with `--beta auto:128`, today's default; its conversion log shows the auto:128 β list, so the restated flags match.

| graph (`bench/convert.py` flags) | ANE vs fp32 graph: chunks min / queries min |
|---|---|
| straight port: `--alpha 1 --rc 1 --norm plain --beta 1 --gelu op` | 0.9786 / 0.9834 |
| residual ×1/16 + norm prescale: `--beta 1 --gelu op` | 0.9882 / 0.9867 |
| + RMSNorm as `layer_norm`, max-subtracted softmax, or max-prescaled norm | 0.9880–0.9882 / 0.9867 (no gain) |
| same graph, first N layers only: N = 6 / 12 / 18 / 21 / 23 | 0.999998 / 0.99999 / 0.99989 / 0.99696 / 0.99019 (chunks min): the error starts in layers 18–23 |
| + per-layer β (`--norm max --rc 1 --beta auto:32 --gelu op`) | 0.99915 / 0.99953 |
| + `--beta auto:128` | 0.99918 / 0.99956 |
| + explicit GELU-tanh (`--norm max --rc 1 --beta auto:128 --gelu tanh`) | **0.999993 / 0.999995** |
| **default:** `--rc 1/128 --norm plain --beta auto:128 --gelu tanh` | **0.999984 / 0.999990** (9% faster than `--norm max`) |
| explicit GELU without β (`--norm max --rc 1 --beta 1 --gelu tanh`) | 0.9893 / 0.9869: both fixes are needed |
| GELU as `x·sigmoid(1.596·(x + 0.044715·x³))`, the same function (`--gelu sigmoid`) | 0.99994 / 0.99998 |
| β graph on `CPU_AND_GPU`, for contrast | 0.999997 / 0.999999 |

In fp32 PyTorch, the rewritten graph matches sentence-transformers at cosine 1.000000 on all 60 fidelity texts (`bench/probe.py 50 1 1`). With the default graph, the full-length buckets reach the 0.99987 / 0.99999 in the results above.

Every bucket places 2,256 ops on the ANE and 6 on the CPU: the embedding `gather` and the integer mask ops. Check it with `bench/ane_bench.py ... --plan`.

## Reproduce

Run everything from the repo root, on Apple silicon.

1. **Environment** (Python 3.12):
   ```sh
   python3.12 -m venv venv && venv/bin/pip install -r requirements.txt
   ```
2. **Weights.** Read and accept the [Gemma Terms of Use](https://ai.google.dev/gemma/terms). Then fetch the sentence-transformers repo (the numbers here used revision `bfa3c846ac738e62aa61806ef9112d34acb1dc5a`):
   ```sh
   venv/bin/hf download unsloth/embeddinggemma-300m --revision bfa3c846ac738e62aa61806ef9112d34acb1dc5a
   ```
   The scripts load `unsloth/embeddinggemma-300m` through the Hugging Face cache. Set `HF_HOME` if your cache is elsewhere, and `HF_HUB_OFFLINE=1` to stop network lookups.
3. **Reference vectors and token lists:**
   ```sh
   bench/guard.sh ref-st venv/bin/python bench/ref_st.py          # results/ref-st-cpu-fp32.{vec.npy,ntok.json}
   bench/guard.sh tok venv/bin/python bench/tokenize_sets.py      # results/tokens.json
   ```
4. **Build the 10 buckets:** `bench/build.sh`. It converts into `pkg/b/*.mlpackage` and compiles into `pkg/c/*.mlmodelc`. Expect 4–7 minutes, up to 8 GB RSS per conversion, and about 12 GB of disk. The per-bucket latency table also uses a 2,048 bucket: `bench/build.sh 2048`.
5. **Benchmark:** use the commands under [Results](#results). To check placement, add `--plan` to any `bench/ane_bench.py` command.
6. **llama.cpp baseline (optional).**
   - Extract the official `llama-b12774-bin-macos-arm64.tar.gz` (sha256 `70311c4751ed3221e63f47769327dd088d7400f76dcfb81c66ec843db165814d`) so that `bin/llama-b12774/llama-server` exists.
   - Put `embeddinggemma-300M-Q8_0.gguf` from `ggml-org/embeddinggemma-300M-GGUF` (sha256 `b5ce9d77a3fc4b3b39ccb5643c36777911cc4eb46a66962eadfa3f5f60490d63`) in `models/`.
   - Then run `bench/lcpp_serve.sh lcpp-q8`.
7. **Another Mac (as for the mini).** Copy the repo, `pkg/c/*.mlmodelc`, `results/tokens.json` and `results/ref-st-cpu-fp32.{vec.npy,ntok.json}`. Only coremltools, numpy and tokenizers are needed there. If the reference files sit elsewhere, point `REF_DIR` at that directory. The first load compiles each bucket for that machine's ANE.

`bench/guard.sh` runs a command under `nice -n 10` and writes `results/LABEL.{log,rsspeak}`. It refuses to start when system free memory is below 30%, and kills the process tree above 16 GB RSS (`MAXKB`) or when free memory drops below 15%. `bench/guard_mini.sh` uses tighter limits for a 16 GB machine (3 GB process tree, 3 GB free).

Re-run from this repo layout on the M4 Pro (2026-11-30, macOS 27.2.1), steps 3 and 5 with the per-bucket `.mlmodelc` files:
- `ref_st.py` and `tokenize_sets.py` reproduced the original reference vectors (cosine ≥ 0.9999998) and token lists (identical);
- `bench/guard.sh repro1130-NE venv/bin/python bench/ane_bench.py CPU_AND_NE results/repro1130-NE pkg/c/eg-64.mlmodelc:64 … pkg/c/eg-1536.mlmodelc:1536 --sets=fid,first64,query` (all 10 buckets written out, as in the mini command): fidelity identical (0.999872 / 0.999989), first 64 chunks 20,541 tok/s, query 2.35 ms.

### Use from Python

```python
import sys; sys.path.insert(0, "bench")
from ane_embed import ANEEmbedder
e = ANEEmbedder("pkg/c", "<path to the model's tokenizer.json>")
q = e.embed_query("how do I configure a remote embedding endpoint")   # (768,), L2-normalised
D = e.embed_documents(["first chunk ...", "second chunk ..."])        # (2, 768)
```

On the 60 fidelity texts its vectors equal those from `bench/ane_bench.py` (cosine ≥ 0.99999994; `bench/embed_check.py pkg/c <tokenizer.json> results/repro1130-NE.vec.npy`). Keep the process resident: the first load compiles for the ANE.

## Server

`server/ane_server.py` is an OpenAI-compatible embeddings server for the compiled buckets. It uses only the standard library (`http.server`) plus numpy, coremltools and tokenizers from `requirements.txt`.

```sh
venv/bin/python server/ane_server.py --models pkg/c --tokenizer <path to the model's tokenizer.json>
# listening on http://127.0.0.1:8095; GET /health returns 200 once all 10 buckets are loaded and warmed
curl -s http://127.0.0.1:8095/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input": ["task: search result | query: how do I run the tests"]}'
```

Options: `--host` (default `127.0.0.1`), `--port` (default `8095`), `--truncate`, `--model-name` (default `embeddinggemma-300m-ane`), `--slice`, `--max-inputs`, `--max-body-mb`, `--max-queue` (default 256), `--drain-s` (default 30), `--log-requests`. The tokenizer is `tokenizer.json` from the `unsloth/embeddinggemma-300m` snapshot (step 2 of [Reproduce](#reproduce)). Only the Rust `tokenizers` library reads it. The server stops coremltools from importing torch and transformers, which saves about 0.2 GB.

**Endpoints**

| endpoint | |
|---|---|
| `POST /v1/embeddings` (also `/embeddings`) | `input`: a string or a list of strings (token-id input is not supported). Optional `model` (echoed back in the response), `encoding_format` (`float` or `base64`, little-endian float32), and `dimensions` (768, 512, 256 or 128: EmbeddingGemma's Matryoshka sizes; truncated, then renormalised in fp32). Returns the OpenAI shape: `data[i].embedding` and `data[i].index` in input order, and `usage.prompt_tokens` / `total_tokens` (real tokens, including `<bos>` and `<eos>`). Every vector is L2-normalised in fp32. |
| `GET /v1/models` | one model: its id, `max_tokens` (1536), the bucket list, the supported `dimensions`, and whether `--truncate` is on |
| `GET /health` | `200 {"status": "ok", ...}` once every bucket is loaded and warmed; `503 {"status": "loading", "loaded": k, ...}` before that. Embedding requests get 503 until then. |
| `GET /metrics` | Prometheus text: requests by path and status, inputs, real and padded tokens, truncated inputs, a request-latency histogram, queue wait, predict time, queue depth, load time, peak RSS |

Errors use the OpenAI shape, `{"error": {"message", "type", "param", "code"}}`, with status 400 for a bad request, 404, 411/413 for a missing or oversized body, 503 while loading, while shutting down, or when `--max-queue` requests are already queued or running, and 500 if a predict fails. `--max-queue` counts every accepted request until its embeddings are done, so it bounds the server's pending work; `ane_embed_queue_depth` in `/metrics` is that count.

**The server adds no prompt prefixes.** Like llama-server, it embeds exactly the text it receives. EmbeddingGemma expects its retrieval prompts, so the client adds them:
- queries: `task: search result | query: <query>`;
- documents: `title: <title or "none"> | text: <document>`.

Vectors embedded without the prompts are a different vector space from vectors embedded with them; don't mix the two in one index. There is no `--prefix-query` / `--prefix-doc`: the OpenAI request has no field that says whether an input is a query or a document, so only the client can choose. For example, a qmd configuration with remote embeddings that adds the prompts itself:

```yaml
models:
  embed: "http://127.0.0.1:8095/v1#embeddinggemma-300m-ane"
  embedOptions:
    format: embeddinggemma   # adds the query and document prompts above
```

qmd checks that the response's `model` equals the id after `#`. The server echoes the request's `model`, so any id works.

**Inputs longer than 1,536 tokens** (the largest bucket):
- **default:** the whole request fails with 400, naming the first such input and its length, e.g. `input[1] is 2002 tokens; the maximum is 1536 (the largest bucket). Split it, or start the server with --truncate`;
- **`--truncate`:** such inputs are truncated as the Hugging Face tokenizer does: `<bos>`, the first 1,534 text tokens, `<eos>`. `usage.prompt_tokens` counts the truncated length, and `/metrics` counts truncated inputs. sentence-transformers would keep up to 2,048 tokens for this model, so a truncated vector is not the reference vector for that text. Build a 2,048 bucket (`bench/build.sh 2048`) to serve the model's full length; the server picks up every `eg-<S>.mlmodelc` in `--models`.

Both paths are tested (`tests/test_server.py`, `TestLength`).

**How it runs the model:**
- One worker thread owns every Core ML model: it loads them with `CPU_AND_NE` set explicitly, warms each bucket with one full-length predict, and is the only thread that calls `predict()`.
- HTTP threads (`ThreadingHTTPServer`) parse, tokenise and validate, then queue the request and wait.
- The worker runs a request's inputs sorted by length, so it walks the buckets in order, each in a persistent input buffer (the crash workaround in [Known issues](#known-issues)).
- It takes `--slice` inputs (default 8) from one request, then serves the next request, round-robin. It picks up newly arrived requests before every slice, so one that arrives mid-slice goes next. So a bulk re-index holds a single query back by at most one slice per other active request: about 0.8 s on the M4 Pro with eight 1,536-token inputs, usually much less. With a stubbed 10 ms predict (`tests/test_server_stub.py`), a query that arrived mid-slice waited for 5 bulk predicts (the rest of that slice), and one behind two bulk requests waited for 13 (at most 16).
- On SIGTERM or SIGINT it stops accepting requests (503), finishes every accepted one for up to `--drain-s` (30 s), then exits. Requests still unfinished after that are dropped. The launchd template's `ExitTimeOut` (40 s) leaves room for the drain.
- Each input is still one `(1, S)` predict: "batching" here means one HTTP round trip and one queue entry per request, not a batched model call.

The log (stderr) has the load and warm-up time of each bucket. The first load after install or a cache eviction compiles every bucket for the ANE: about 2 minutes for 10 buckets (see [Limits](#limits)). A cached start took 1.0–1.7 s on the M4 Pro and 1.0–2.2 s on the mini, including the warm-up predicts. `/health` stays at 503 until the end.

### Server results

Run through HTTP on localhost with `bench/http_bench.py`, compared with `bench/ane_bench.py` in-process on the same machine the same day (2026-11-30): the MacBook Pro (M4 Pro) and the Mac mini (M4) from [Results](#results). Both were run without `nice` or the memory guard. Each HTTP figure is the median of 3 benchmark runs on one server process; the in-process figures are the better of 2–3 runs. HTTP tok/s counts `usage.prompt_tokens` and includes tokenisation, JSON and HTTP. The in-process figures use pre-tokenised input.

| | M4 Pro: in-process | M4 Pro: HTTP | M4 Mac mini: in-process | M4 Mac mini: HTTP |
|---|---|---|---|---|
| first 64 chunks (38,070 tokens), 1 request of 64 | 20,549 tok/s | **20,273 tok/s** (−1.3%) | 19,503 tok/s | **19,285 tok/s** (−1.1%) |
| first 64 chunks, 1 chunk per request | – | 19,916 tok/s (−3.1%) | – | 18,857 tok/s (−3.3%) |
| all 256 chunks (166,535 tokens), 4 requests of 64 | 20,019 tok/s | **19,776 tok/s** (−1.2%) | 18,672 tok/s | **18,486 tok/s** (−1.0%) |
| one query, p50 / p90 | 2.36 / 2.38 ms | **2.84 / 2.92 ms** (+0.5 ms) | 3.69 / 3.73 ms | **4.20 / 4.26 ms** (+0.5 ms) |
| fidelity: chunks min, over 512 min, queries min | 0.999872, 0.999872, 0.999989 | identical | 0.999872, 0.999872, 0.999989 (mini table above) | identical |
| peak RSS (`ru_maxrss`) | 0.72 GB | 0.83 GB | 0.44 GB | 0.74 GB |

The HTTP overhead is about 1% on batched throughput, 3% when each chunk is its own request, and 0.5 ms per query, on both machines. The server's peak RSS was 0.1 GB above the benchmark's on the M4 Pro and 0.3 GB above on the mini (the benchmark uses pre-tokenised input and never loads the tokenizer). Peak RSS varied between server runs: 0.71–0.93 GB on the M4 Pro, 0.51–0.74 GB on the mini. The server's vectors are bit-identical to `bench/ane_embed.py` on the 60 fidelity texts, batched or one at a time (`tests/test_server.py`).

Commands (from the repo root):

```sh
# in-process
venv/bin/python bench/ane_bench.py CPU_AND_NE results/inproc pkg/c/eg-64.mlmodelc:64 … pkg/c/eg-1536.mlmodelc:1536 --sets=first64,all256,query
# HTTP: start the server, then run the client 3 times
venv/bin/python server/ane_server.py --tokenizer <tokenizer.json> --port 8095 &
venv/bin/python bench/http_bench.py http://127.0.0.1:8095 results/http --pid=<server pid>
```

`http_bench.py` sends every request over one keep-alive connection: `fid` (the 60 fidelity texts in one request, checked against `results/ref-st-cpu-fp32.vec.npy`), `first64` (batched, then one chunk per request, best of 2), `all256` (in requests of `--batch`, default 64, the most qmd sends at once), and `query` (the 10 queries × 10, one per request). It reads the server's peak RSS from `/metrics`.

Run-to-run noise: the first `all256` pass after a server start was 7–20% slower than later passes in 8 of 16 starts: 5 of 7 under `nice -n 10` (as `bench/guard.sh` runs it), 3 of 9 without. It happened in 1 of 13 in-process runs as well (17,232 tok/s on the M4 Pro, under background system load). Later passes were steady. The cause is not identified. Seven of the 16 server starts, and 8 of the 13 in-process runs (scratch probes of the same router, not `ane_bench.py`), were recorded from console output only; their raw files were not kept. The table uses servers run without `nice`; one M4 Pro HTTP run had a slow first pass (17,339 tok/s), which the median leaves out; don't run the service at a lowered priority (`Nice`, or `ProcessType` `Background`, in launchd).

### Server tests

```sh
ANE_TOKENIZER=<tokenizer.json> venv/bin/python -m unittest tests.test_server -v
```

They start two servers (default and `--truncate`) on ports 18195 and 18196 (`ANE_TEST_PORT` moves them) and compare them with `bench/ane_embed.py` loaded in the test process:
- the response shape, `base64`, `dimensions`, `/v1/models`, `/health` (503 while loading, then 200), `/metrics`, and error responses;
- the 60 fidelity texts in one request vs `ane_embed.py` (cosine ≥ 0.9999999; in practice bit-identical), and one text per bucket;
- a mixed-length batch vs the same texts one per request (cosine ≥ 0.9999999; bit-identical);
- the 400 and `--truncate` paths;
- 8 concurrent clients, 12 requests each, each starting together and opening a new connection per request, all checked against `ane_embed.py`;
- an idle period (`ANE_IDLE_SECONDS`, default 600; 0 skips it) after requests on every bucket, then the same requests again: the server must still be alive with the same vectors.

All 13 passed with an 11-minute idle on both machines: 729 s in total on the M4 Pro, 689 s on the mini (peak RSS 2.1 GB for the three processes). The concurrency test first failed on the mini with `Connection reset by peer`: `ThreadingHTTPServer`'s default listen backlog of 5 overflowed when 8 clients connected at once. It failed 3 of 3 times like that, and passed 3 of 3 once the backlog was raised to 128 (one failing run has a saved log; the rest were recorded from console output).

`tests/test_server_stub.py` replaces the model with a stub (no Core ML; the HTTP cases need `ANE_TOKENIZER`) and checks the scheduling and HTTP edges:
- a query that arrives mid-slice runs after the rest of that slice, and one behind two bulk requests after at most one slice of each;
- with `max_queue=4`, a fifth request while four are queued or running gets 503, and `ane_embed_queue_depth` reads 4;
- shutdown finishes accepted requests, refuses new ones, and the worker exits;
- a negative `Content-Length` gets 400, and `/metrics` labels 404s `path="other"`, never with the client's path.

On the M4 Pro, after the review fixes, both files passed together: 20 tests in 27 s, with the idle test skipped. With the stub, a mid-slice query waited for 5 bulk predicts (88 ms at 10 ms each); before the fix it waited for 13.

### Run as a service (launchd)

`deploy/com.example.embeddinggemma-ane.plist` is a per-user launchd agent template with `RunAtLoad`, `KeepAlive` (restart on any exit, at most every 30 s) and log paths of your choosing.

1. Replace every `/ABSOLUTE/PATH/...` placeholder (launchd does not expand `~`). Change the label if you like.
2. Keep the repo, venv, models, tokenizer and logs **outside** `~/Documents`, `~/Desktop` and `~/Downloads`. macOS privacy controls (TCC) guard those folders (the same applies to iCloud Drive and removable or network volumes). A launchd agent that reads them waits on a permission check instead of starting: in a test from a repo under `~/Documents`, the Python process sat blocked in `open()` and never bound its port.
3. Install and start it:
   ```sh
   cp deploy/com.example.embeddinggemma-ane.plist ~/Library/LaunchAgents/
   launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.example.embeddinggemma-ane.plist
   curl -s http://127.0.0.1:8095/health   # 503 while loading, then 200
   ```
4. To restart or stop: `launchctl kickstart -k gui/$(id -u)/com.example.embeddinggemma-ane` or `launchctl bootout gui/$(id -u)/com.example.embeddinggemma-ane`.

A model-load failure exits non-zero, and `KeepAlive` retries it every 30 s. The first start after install compiles the buckets (about 2 minutes); clients should poll `/health` until it returns 200; during a first-time compile it can be slow to answer, so poll with a generous timeout. The template has not been run as an installed agent; a copy with real paths was started under `launchctl bootstrap` only for the TCC check in step 2.

### Server limits

- **One model worker, one ANE.** Requests are served one slice at a time, so concurrent clients share the throughput above; they don't add to it.
- **Fixed buckets and padding** apply as in [Limits](#limits). `/metrics` reports real and padded tokens.
- **No authentication and no TLS.** It binds to `127.0.0.1` by default. Put it behind something else before exposing it with `--host`.
- **Memory:** 0.5–0.9 GB RSS with 10 buckets. Loading the 262k-entry tokenizer alone peaks at about 0.4 GB. The ANE side is not visible without root.
- **No token-id input, no `user` field handling, no streaming.** `model` is not checked: any id is accepted and echoed.
- **Not tested** under an installed launchd agent, across a reboot, or with a real client: qmd has not been run against it, only `bench/http_bench.py`, the tests and curl.

## Known issues

- **A crash with several models loaded.** Core ML releases the previous input's `MLFeatureValue` on a background queue (`MLE5ExecutionStream resetAfterLingering`). When that drops the last reference to a numpy array, coremltools frees it without the GIL. The result is a SIGSEGV in `_PyObject_Free` after some idle time. The workaround is persistent per-shape input buffers, filled in place; both `ane_bench.py` and `ane_embed.py` do this.
- The conversion monkey-patches the coremltools 9.0 torch `_cast` op, which fails on NumPy 2 one-element arrays (see `bench/convert.py`). coremltools warns that torch 2.15 is untested; conversion worked with it.

## Files

| path | what |
|---|---|
| `bench/eg_ane.py` | the model re-implemented for tracing: attention masks, the α/β folds (`fold_scales`, `calib_beta`), GELU variants, the fp16 simulation probe |
| `bench/convert.py` | one Core ML package per call: a fixed length, `enum:` or `range:` shapes, optional `--q8` |
| `bench/build.sh` | convert and compile the 10 default buckets |
| `bench/make_multifn.py`, `bench/run_mf10.sh` | merge buckets into one multifunction package and benchmark it |
| `bench/ane_bench.py` | bucket router benchmark: fidelity, throughput, query latency, `--plan` placement |
| `bench/ane_embed.py`, `bench/embed_check.py` | minimal embedder library and CLI, and its check against `ane_bench.py` |
| `server/ane_server.py` | OpenAI-compatible `/v1/embeddings` server ([Server](#server)) |
| `bench/http_bench.py`, `tests/test_server.py`, `tests/test_server_stub.py` | the server's HTTP benchmark, its tests on the real buckets, and its scheduling/HTTP tests with a stubbed model |
| `deploy/com.example.embeddinggemma-ane.plist` | launchd agent template for the server |
| `PORTING.md` | lessons for porting this approach to another NPU (OpenVINO, QNN, Ryzen AI) |
| `bench/bucket_lat.py`, `bench/load_test.py`, `bench/load_sep.py`, `bench/load_mf.py` | per-bucket latency, compile, and load-time tests |
| `bench/diag.py`, `bench/diag_sweep.sh`, `bench/diag_variants.txt`, `bench/probe.py`, `bench/layerstats.py` | precision diagnosis |
| `bench/ref_st.py`, `bench/tokenize_sets.py` | reference vectors and pre-tokenised inputs |
| `bench/lcpp_serve.sh`, `bench/lcpp_bench.py` | llama.cpp baseline over HTTP |
| `bench/guard.sh`, `bench/guard_mini.sh`, `bench/gpu_sample.sh`, `bench/multi_test2.py` | memory guard, GPU sampler, crash stress test |
| `data/corpus.json`, `data/make_corpus.py`, `data/THIRD_PARTY.md` | benchmark text (256 chunks + 10 queries), the script that cut it (it cannot regenerate it exactly), and its sources and licences |
| `repro/` | standalone repro of the ANE `gelu` precision loss |
| `eg2/` | EmbeddingGemma 2: text and image conversion, server and tests ([eg2/README.md](eg2/README.md)) |

## Licence

The code is Apache-2.0 (`LICENSE`). `NOTICE` lists the parts that come from elsewhere:
- a modified coremltools function (BSD-3-Clause);
- the excerpts in `data/corpus.json`, each under the licence of its source (`data/THIRD_PARTY.md`).

The EmbeddingGemma-300M weights are not included. They are under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and the [Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy). The Core ML models you build are derived from them, so if you share those models, the Gemma terms apply. (EmbeddingGemma 2 is licensed differently, under Apache 2.0: see [`eg2/README.md`](eg2/README.md#licence).)
