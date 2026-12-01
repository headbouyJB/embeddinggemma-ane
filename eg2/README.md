# EmbeddingGemma 2 on the Apple Neural Engine

This directory runs [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) (`google/embeddinggemma-2`, revision `914f7f89142e33e77833254d9c9b90c3cef7303b`) on the Apple Neural Engine (ANE) in fp16, for text, images, and mixed text+image inputs. The vectors stay within cosine 0.99999 of the fp32 sentence-transformers model on text, and within 0.99993 on images and mixed inputs.

It uses the same approach as the [EmbeddingGemma-300M build](../docs/embeddinggemma-300m.md) in this repo: fixed-length Core ML models ("buckets"), a router that pads each input to the smallest bucket that fits, and an attention mask. What differs for EG2:

- **One fp16 fix is enough:** GELU-tanh written out (`x*x*x`, never `pow`) instead of Core ML's `gelu` op, in the MLP and in the new per-layer-embedding (PLE) gate. None of the three EG-300M fixes are needed ([Precision](#precision-on-the-ane)).
- **The full-attention layers use an exact multi-query fold, not transformers' repeated key/value head.** The repeat form is numerically wrong on the ANE at 2,048 tokens (heads 1–3 of the attention); the fold is correct at every shape built, 2048 included. `bench/build.sh` still validates every bucket on the ANE before it can be served, and the server loads only buckets whose metadata says they were built with the fold ([Known issues](#known-issues)).
- **Images** run through the vision tower as 4 stage packages on the ANE. Their soft tokens go into the unchanged text buckets.
- **The server** (`server/eg2_server.py`) takes text, images, mixed inputs, content parts and multipart uploads. URLs are never fetched.

There are **no weights, converted models or test images in git**. You download the weights yourself (Apache 2.0, see [Licence](#licence)), and the scripts derive everything else on your machine ([Reproduce](#reproduce)).

Every command here runs from this directory (`eg2/`), with the repo's venv at `../venv`.

## Quick start: just the server

For running the server only. The benchmarks and the research behind it are under [Reproduce](#reproduce).

You need an Apple silicon Mac, Python 3.12 (`python3.12` on the PATH, for example from Homebrew), enough RAM for the build (tested on 24 GB; the build peaked at 7.0 GB for 64–1536 and 8.9 GB for the long buckets; the server takes up to about 1.5 GB with vision loaded, 0.9 GB text only), and the disk space under [Times, memory and disk](#times-memory-and-disk). Nothing here needs `sudo`; everything lands in the clone, except the model download, which goes to the Hugging Face cache (`~/.cache/huggingface` unless `HF_HOME` says otherwise).

```sh
git clone https://github.com/headbouyJB/embeddinggemma-ane.git
cd embeddinggemma-ane/eg2

# 1. Python environment (the repo's venv is ../venv)
python3.12 -m venv ../venv
../venv/bin/pip install -r ../requirements.txt -r requirements.txt

# 2. Weights: downloads google/embeddinggemma-2 at the pinned revision (about 1.5 GB, i.e. 1.4 GiB; not gated, Apache 2.0)
#    into the Hugging Face cache, then writes weights/ (about 1.2 GB)
../venv/bin/python bench/prepare_weights.py

# 3. Reference vectors that the build validates each bucket against (sentence-transformers fp32 on the CPU).
#    Output goes to results/ref-st.log
bench/guard.sh ref-st ../venv/bin/python bench/ref_st.py

# 4. Text buckets up to 1,536 tokens per input. Each one is converted, compiled, then checked on the ANE;
#    a bucket that fails the check is never put in pkg/c/ (see results/build-failed.txt)
bench/lock.sh bench/build.sh 64 384 512 640 768 896 1024 1152 1280 1536
#    optional, for inputs up to 4,096 tokens: also build the long buckets
bench/lock.sh bench/build.sh 1792 2048 2304 3072 4096

# 5. Optional, for images: test images, their fp32 reference, the vision packages, then the check on the ANE.
#    The check's output goes to results/e2e-ne-stages.log, not the terminal: `grep CHECK results/e2e-ne-stages.log`
#    must show "CHECK ok" before you serve the vision packages (the command also exits non-zero on failure)
../venv/bin/python vision/make_images.py
bench/guard.sh ref-mm ../venv/bin/python vision/ref_mm.py results/vision-ref
bench/lock.sh vision/build_vision.sh
bench/lock.sh bench/guard.sh e2e-ne-stages bench/to.sh 900 ../venv/bin/python vision/e2e_ane.py CPU_AND_NE pkg/v/eg2-vision-2520-s0-4.mlmodelc,pkg/v/eg2-vision-2520-s4-8.mlmodelc,pkg/v/eg2-vision-2520-s8-12.mlmodelc,pkg/v/eg2-vision-2520-s12-16.mlmodelc results/e2e-ne-stages.json

# 6. Run it (text only)
../venv/bin/python server/eg2_server.py --text-models pkg/c --weights weights --port 8096
#    with images: add the 4 stage packages, one comma-separated argument
#    --vision-model pkg/v/eg2-vision-2520-s0-4.mlmodelc,pkg/v/eg2-vision-2520-s4-8.mlmodelc,pkg/v/eg2-vision-2520-s8-12.mlmodelc,pkg/v/eg2-vision-2520-s12-16.mlmodelc
```

Then, in another terminal:

```sh
curl -s http://127.0.0.1:8096/health     # 503 while the buckets load, then 200 with the bucket list
curl -s http://127.0.0.1:8096/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model": "embeddinggemma-2-query", "input": "how do I run the tests"}' | head -c 200
```

`bench/guard.sh` refuses to start when less than 30% of memory is free, and stops its command if free memory drops below 15%; it writes the command's output to `results/<label>.log`. `bench/lock.sh` makes ANE jobs wait for each other. If step 4 lists a bucket in `results/build-failed.txt`, the server simply runs without it; an input then goes to the next larger bucket, or gets a 400 if none is left.

To run it as a login service, use the template `../deploy/com.example.embeddinggemma2-ane.plist` with the steps under [Run as a service](../docs/embeddinggemma-300m.md#run-as-a-service-launchd) on the EmbeddingGemma-300M page, reading `com.example.embeddinggemma2-ane` for the label and plist name and port 8096 for 8095 (keep the clone outside `~/Documents`, `~/Desktop` and `~/Downloads` for that). The repo does not install it, and this EG2 template has never been run as an installed agent.

### Point an agent's memory system at it

- **Base URL:** `http://127.0.0.1:8096/v1` (OpenAI-compatible `POST /v1/embeddings`; `GET /v1/models`, `GET /health`).
- **Model names and prompts:** EmbeddingGemma 2 wants a prompt on every input, and plain OpenAI-style clients send none. Pick one of:
  - use the model name `embeddinggemma-2-query` for queries and `embeddinggemma-2-document` for documents being indexed; the server adds `task: search result | query: ` or `title: none | text: `;
  - or let the client add the prefixes itself (for example qmd's `embedOptions.format: embeddinggemma`) and use any model name; the server then adds nothing;
  - or, for a client that can only send one model name, start the server with `--default-prompt document` and accept that queries are embedded as documents (probably worse retrieval than with the query prompt; not measured).

  Text that already starts with an EmbeddingGemma prefix never gets a second one ([prefix guard](#server)). The full rules are under [Server](#server).
- **Length:** at most 4,096 tokens per input with all buckets, 1,536 with the first ten (`max_tokens` in `/v1/models` and `/health`). A longer input gets a 400 that names it, so **the client must chunk** its documents below that. `"truncate": true` in a request cuts an over-long text to the limit instead (the rest is not embedded).
- **Dimensions:** 768 by default; `"dimensions": 512`, `256` or `128` gives the Matryoshka sizes (truncated and renormalised). Use the same size for indexing and queries.
- **Vectors are L2-normalised**, so cosine similarity and dot product are the same.
- **Security:** it listens on `127.0.0.1` only, with no authentication and no TLS. Do not expose it with `--host` without something in front of it.
- **Startup:** poll `/health` until it returns 200 before sending work. The first start can compile buckets for the ANE again even though step 4's check already loaded them: in the fresh-clone run below, 8 of the 14 buckets came from the cache and 6 (1280 and up) compiled again, so the first start took 154 s. After that a restart took 4.0 s. Keep the server running.

Example for [qmd](https://github.com/tobi/qmd)-style configs that name a remote embedder by URL and model (the key names depend on your client):

```yaml
models:
  embed: "http://127.0.0.1:8096/v1#embeddinggemma-2-ane"
  embedOptions:
    format: embeddinggemma    # the client adds the prefixes; the server adds none
```

This exact setup was tested with a qmd build that has `embedOptions` (a fork; upstream qmd sends raw text to remote embedders): 256 public chunks from `../data/corpus.json` indexed as 266 qmd chunks in 14 s, and each of the 10 corpus queries had a related chunk in its top 3. By our reading of the full chunks, the first hit was on topic for 8 of the 10: for example, "license terms for redistribution" got a chunk that holds the MIT licence text, and "how to run tests" got the "Running the Test Suite" section (`npm run unit`). The two misses: "streaming response parser" got an argument-parser chunk first (the two stream chunks came second and third), and "command line flags for verbose logging" got a general option-parsing chunk with no verbose or logging flag in it. This is a smoke test, not a retrieval benchmark. qmd's plain `vsearch` and `query` also expand the query with a local GGUF model; the test used its structured `vec:` / `lex:` queries with `--no-rerank`, which need only the embedder.

### Times, memory and disk

Measured by following this quick start literally in a fresh clone on the MacBook Pro below (M4 Pro, 24 GB, macOS 27.2.1, 2026-11-30), with the Hugging Face cache in a new, empty directory (with the code before the MQA fold: 14 buckets, no 2048):

| step | wall time | peak memory | disk |
|---|---|---|---|
| 1. venv + pip install | 35 s, downloading about 220 MB of wheels on a fast connection (45 wheels downloaded, 7 from pip's cache) | – | 1.2 GB (`../venv`) |
| 2. weights | 63 s (57 s of it the download) | – | 1.5 GB (1.4 GiB) Hugging Face cache + 1.2 GB `weights/` |
| 3. reference vectors | 39 s | 6.6 GB | small |
| 4. the ten buckets up to 1536 | 10 min 50 s (37–93 s per bucket, check included) | 3.3–7.0 GB | 2.6 GB (`pkg/c/`) |
| 4. the long buckets 1792, 2304, 3072, 4096 | 11 min 34 s (112, 132, 182, 268 s) | 7.2–8.9 GB | 3.8 GB for all 14 |
| 4. the 2048 bucket, added with the MQA fold (not part of the fresh-clone run; from the rebuild of all 15) | 117 s | 6.0 GB | 4.0 GB for all 15 |
| 5. images, references, vision packages, check | 2 s + 46 s + 74 s + 76 s | 4.4 GB (reference), 3.4–3.5 GB per stage, 7.1 GB for the single package | 581 MB `pkg/v/` (the 4 stages are 290 MB; the single package, for `--vision-cu gpu`, another 290 MB) + 514 MB `results/vision-ref/` (only the check reads it; delete it afterwards if you like) |
| 6. first server start | 154 s (8 buckets cached, 6 compiled again) | not logged in this run; see the next row | – |
| 6. later restarts | 4.0 s | measured separately (2026-12-01, all buckets cached, `ps -o rss`, two starts): server 0.37 and 0.89 GB after start, text only; after one image request, server 0.27 and 0.90 GB plus vision child 0.47 and 0.55 GB, so up to about 1.5 GB in all (GB = 10⁹ bytes; `ps` reports KiB). The server's RSS varies from start to start | – |

All 14 buckets passed the ANE check (docs min 0.999990–0.999995, queries min 0.999993), and the image check printed `CHECK ok` (min 0.999936, the same figures as under [Results: images](#results-images-and-mixed-inputs)). Everything together took about 8.6 GiB of disk (7.2 GiB in the clone plus 1.4 GiB of Hugging Face cache). Served vectors from this fresh build were bit-identical to those of the earlier (repeat-form) build, for text, a 3,089-token document, images and mixed inputs; the MQA-fold build gives bit-identical vectors too ([Results: text](#results-text)).

## Results: text

The same benchmark text as the EG-300M build: `../data/corpus.json` (256 Markdown chunks of public text, sources in `../data/THIRD_PARTY.md`) and 10 queries. Documents get the `title: none | text: ` prompt, and queries get `task: search result | query: `. Fidelity is the cosine to sentence-transformers fp32 on the CPU, on 60 texts: the first 50 chunks (up to 1,028 tokens, 29 of them over 512) and the 10 queries. "Long docs" are 8 documents of 1,700–8,000 tokens, made by joining consecutive corpus chunks (`eg2_ane.long_texts`). Tokens per second count real tokens only; padding is a cost inside the figures.

### MacBook Pro, Apple M4 Pro, 24 GB, macOS 27.2.1 (2026-11-30)

ANE: 15 buckets (64, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1536, 1792, 2048, 2304, 3072, 4096), built with the MQA fold (2026-12-01), per-bucket `.mlmodelc`, `CPU_AND_NE`, in-process with pre-tokenised input; the fp16 embedding-row gather is timed. llama.cpp: release b12774 with `embeddinggemma-2-Q8_0.gguf` from `ggml-org/embeddinggemma-2-GGUF` (Metal), `llama-server --embedding -c 8192 -b 8192 -ub 8192 -np 1`, one text per HTTP request, on the same machine.

| | ANE, 15 buckets | llama.cpp b12774 Q8_0 |
|---|---|---|
| first 64 chunks, one at a time (38,070 tokens) | **13,764 tok/s** (23.1 chunks/s), padding +11% | 10,763 tok/s (18.1 chunks/s) |
| all 256 chunks (166,747 tokens) | **12,967 tok/s** (19.9 chunks/s), padding +10% | 10,640 tok/s (16.3 chunks/s) |
| 8 long docs, 1,700–8,000 tokens | 5,266 tok/s (25,092 tokens: the 6,063- and 8,000-token docs truncated to 4,096) | **6,908 tok/s** (30,963 tokens, not truncated) |
| one query, median / p90 | **3.35 / 3.40 ms** (in-process) | 6.69 / 7.32 ms (includes localhost HTTP) |
| fidelity: chunks min / mean | **0.999995 / 0.999997** | 0.999889 / 0.999906 |
| fidelity: chunks over 512 tokens, min | **0.999995** | 0.999890 |
| fidelity: queries min / mean | **0.999993 / 0.999995** | 0.999947 / 0.999956 |
| fidelity: long docs that fit in 4,096 (up to 4,000 tokens), min | **0.999985** | 0.999894 (all 8) |
| Matryoshka 512 / 256 / 128: chunks min | 0.999995 / 0.999996 / 0.999996 | 0.999894 / 0.999906 / 0.999933 |
| Matryoshka 512 / 256 / 128: queries min | 0.999993 / 0.999994 / 0.999995 | 0.999948 / 0.999953 / 0.999967 |
| peak RSS | 0.91 GB (`ru_maxrss`, 15 buckets) | 1.12 GB (server) |
| GPU utilisation (`ioreg`) | mean 0.0%, max 1%, over a run that includes 184 s of first-load ANE compiles (the earlier 14-bucket run: mean 9.9%, max 66%; idle baseline 1.0%) | mean 70.3%, max 100% |

On this Mac the ANE does 22–28% more tokens per second than llama.cpp Q8_0 on chunks of up to about 1,300 tokens, and a query takes half the time. Its error against fp32 is about 20× smaller (1 − cos on the chunks min: 5e-6 vs 1.1e-4). On the 8 long docs llama.cpp is faster (6,908 vs 5,266 tok/s), and the ANE build stops at 4,096 tokens per input. Matryoshka sizes are truncate-and-renormalise on both sides.

Against the earlier 14-bucket set without 2048 (repeat form; same texts, measured 2026-11-30): 13,584 and 12,779 tok/s, 5,047 tok/s on the long docs, query 3.41 / 3.46 ms, peak RSS 0.85 GB; the fidelity rows were the same. The two builds' vectors are bit-identical on all 60 fidelity texts and all 8 long docs, including the 2,000-token doc that now goes to the 2048 bucket instead of 2304; the long-doc gain comes from that smaller bucket. The cached reload of the 14 buckets in a fresh process gave a query median / p90 of 3.33 / 3.37 ms (not re-run for 15).

On a private set of 1,085 document chunks (up to 1,467 tokens) and 58 queries, checked locally against its own fp32 reference, the minimum cosine was 0.999970 for chunks and 0.999986 for queries. That set is not in this repo.

Commands (after [Reproduce](#reproduce) steps 1–4; `bench/run_rest.sh` runs the first three):

```sh
# ANE router bench: fidelity, long docs, throughput, query latency, compute plan (the 15-bucket run used the label router-mqa)
bench/lock.sh bench/gpu_sample.sh results/router-NE.gpu bench/guard.sh router-NE bench/to.sh 1800 ../venv/bin/python bench/ane_bench.py CPU_AND_NE results/router-NE pkg/c/eg2-64.mlmodelc:64 pkg/c/eg2-384.mlmodelc:384 pkg/c/eg2-512.mlmodelc:512 pkg/c/eg2-640.mlmodelc:640 pkg/c/eg2-768.mlmodelc:768 pkg/c/eg2-896.mlmodelc:896 pkg/c/eg2-1024.mlmodelc:1024 pkg/c/eg2-1152.mlmodelc:1152 pkg/c/eg2-1280.mlmodelc:1280 pkg/c/eg2-1536.mlmodelc:1536 pkg/c/eg2-1792.mlmodelc:1792 pkg/c/eg2-2048.mlmodelc:2048 pkg/c/eg2-2304.mlmodelc:2304 pkg/c/eg2-3072.mlmodelc:3072 pkg/c/eg2-4096.mlmodelc:4096 --plan --sets=fid,long,first64,all256,longtput,query

# cached reload in a fresh process: same buckets, --sets=query, label router-NE-reload

# full-bucket latency (median of 15 predicts, 7 above 2048)
bench/lock.sh bench/guard.sh blat-post bench/to.sh 900 ../venv/bin/python bench/bucket_lat.py CPU_AND_NE results/blat-post.json pkg/c/eg2-64.mlmodelc:64 pkg/c/eg2-512.mlmodelc:512 pkg/c/eg2-1024.mlmodelc:1024 pkg/c/eg2-1536.mlmodelc:1536 pkg/c/eg2-1792.mlmodelc:1792 pkg/c/eg2-2304.mlmodelc:2304 pkg/c/eg2-3072.mlmodelc:3072 pkg/c/eg2-4096.mlmodelc:4096 pkg/c/eg2-2048.mlmodelc:2048

# MQA fold vs the repeat-form build at matched shapes: 3 runs each, with the old pkg/c moved aside to pkg/c-old/ first
for r in 1 2 3; do
  bench/lock.sh bench/to.sh 900 ../venv/bin/python bench/bucket_lat.py CPU_AND_NE results/blat-old-$r.json pkg/c-old/eg2-512.mlmodelc:512 pkg/c-old/eg2-1536.mlmodelc:1536 pkg/c-old/eg2-1792.mlmodelc:1792 pkg/c-old/eg2-2048.mlmodelc:2048 pkg/c-old/eg2-2304.mlmodelc:2304
  bench/lock.sh bench/to.sh 900 ../venv/bin/python bench/bucket_lat.py CPU_AND_NE results/blat-mqa-$r.json pkg/c/eg2-512.mlmodelc:512 pkg/c/eg2-1536.mlmodelc:1536 pkg/c/eg2-1792.mlmodelc:1792 pkg/c/eg2-2048.mlmodelc:2048 pkg/c/eg2-2304.mlmodelc:2304
done

# llama.cpp baseline (Reproduce step 7)
bench/to.sh 900 bench/gpu_sample.sh results/lcpp-eg2-q8.gpu bench/lcpp_serve.sh lcpp-eg2-q8
```

In zsh, write bucket lists out as above: an unquoted `$VAR` does not word-split there.

### Mac mini, Apple M4, 16 GB, macOS 27.2 (2026-11-30)

ANE: 12 buckets (64 … 1536, 2304, 4096; no 2048), built on the MacBook and copied over unchanged. These are repeat-form buckets from before the MQA fold, so they carry no build marker: the current server skips them unless started with `--allow-unmarked-buckets`. The mini has not been re-run with the MQA-fold build; since the two builds give bit-identical vectors on the MacBook and the same speed within 2%, the figures below should carry over (inferred, not measured). llama.cpp: the same b12774 build and GGUF, through the same client. One process at a time, under `nice -n 10` and `bench/guard_mini.sh`, with a time limit on every load.

| | ANE, 12 buckets, `CPU_AND_NE` | llama.cpp b12774 Q8_0 |
|---|---|---|
| first 64 chunks, one at a time | **11,835 tok/s** (19.9 chunks/s), padding +11% | 5,621 tok/s (9.4 chunks/s) |
| all 256 chunks | **10,988 tok/s** (16.9 chunks/s), padding +10% | 5,548 tok/s (8.5 chunks/s) |
| 8 long docs, 1,700–8,000 tokens (not the same work: see the token counts) | 4,132 tok/s over 25,092 tokens (the 6,063- and 8,000-token docs truncated to 4,096: cosine 0.970) | 3,579 tok/s over 30,963 tokens (not truncated; cosine ≥ 0.99989) |
| one query, median / p90 | **4.99 / 5.06 ms** (in-process) | 9.44 / 10.72 ms (includes localhost HTTP) |
| fidelity: chunks min, over 512 min, queries min | **0.999995, 0.999995, 0.999993** (the same as on the MacBook) | 0.999889, 0.999890, 0.999947 |
| Matryoshka 512 / 256 / 128: chunks min | 0.999995 / 0.999996 / 0.999996 | 0.999894 / 0.999906 / 0.999933 |
| peak RSS | 0.62 GB | 1.06 GB (server) |
| GPU utilisation, mean | 8.4% (idle baseline on this mini: 8.8%) | 96.8% |

On this mini the ANE build does about twice the throughput of llama.cpp Q8_0 on chunks, and a query takes about half the time, with the GPU left idle. Full-bucket latency: 5.0 ms (64), 37 ms (512), 90 ms (1024), 157 ms (1536), 320 ms (2304), 902 ms (4096). The first load compiled each bucket in 6.2 s (64) to 18.1 s (1536), 23.9 s (2304) and 40.5 s (4096), 192 s (about 3.2 minutes) for all 12; a cached load in a fresh process took 0.07 s per bucket. Every bucket's compute plan was the same as on the MacBook (2,839 ANE ops, 1 CPU cast).

Commands, one step at a time: `bash bench/mini_run.sh first`, then `router`, `idle` and `lcpp` ([Reproduce](#reproduce) step 9).

### Full-bucket latency and first load (M4 Pro)

| bucket (tokens) | 64 | 512 | 1024 | 1536 | 1792 | 2048 | 2304 | 3072 | 4096 |
|---|---|---|---|---|---|---|---|---|---|
| ms per predict | 3.43 | 32.35 | 77.66 | 131.08 | 161.64 | 211.11 | 265.45 | 485.56 | 872.43 |
| tok/s at a full bucket | 18,657 | 15,825 | 13,186 | 11,718 | 11,087 | 9,701 | 8,680 | 6,327 | 4,695 |

The row above is the repeat-form build (its 2048 bucket gave wrong vectors). The MQA-fold build at matched shapes, median of 3 runs (each the median of 15 predicts, 7 above 2048), against the repeat-form buckets in the same session:

| bucket (tokens) | 512 | 1536 | 1792 | 2048 | 2304 |
|---|---|---|---|---|---|
| repeat form, ms | 32.00 | 129.82 | 161.08 | 210.31 | 264.18 |
| **MQA fold, ms** | **31.51** | **129.74** | **161.55** | **206.32** | **264.08** |
| change | −1.5% | −0.1% | +0.3% | −1.9% | −0.0% |

So the fold costs no measurable time (−1.9% to +0.3%); 2048 now runs at 9,926 tok/s at a full bucket.

The first load of each bucket compiles it for the ANE: 6.6, 10.4, 11.4, 12.5, 13.3, 14.4, 14.9, 16.2 and 17.7 s for 64–1280; 20.6, 24.5, 31.0 and 41.5 s for 1792, 2304, 3072 and 4096; 24.1 s for 2048. In a fresh process afterwards, each bucket loaded from the cache in 0.06–0.08 s; all 14 stayed cached. (Repeat-form build. The MQA-fold build's router run compiled 6.6–17.6 s for 64–1280 and 33.7 / 45.4 s for 3072 / 4096; its 512 and 1536–2304 buckets were already cached by the runs before it.)

Every bucket of the MQA-fold build places 2,799 ops on the ANE and 1 on the CPU (an input `cast`; the embedding gather is done by the client); the repeat-form build had 2,839. Check it with `--plan`.

## Results: images and mixed inputs

Test set: 58 cases on 21 images: each image bare, each image with the document prompt, and 16 mixed text+image inputs (`vision/cases.py`). The images are made by `vision/make_images.py` ([Reproduce](#reproduce) step 8). The fp32 reference is sentence-transformers on the CPU (`vision/ref_mm.py`). Unless marked as the mini, every figure is from the MacBook Pro above (M4 Pro, 2026-11-30). On the mini, fidelity and single-image speed were measured ([below](#on-the-mac-mini)); the server load test was not run there.

### Fidelity through the serving path

The path: `server/eg2_mm.py` decodes and resizes the image, computes 2-D RoPE and position embeddings on the client, runs the vision package(s), and writes the soft tokens into the text buckets on the ANE.

| vs sentence-transformers fp32 | 4 stage packages on the ANE (served) | one package on the ANE | one package on the GPU (`--vision-cu gpu`) |
|---|---|---|---|
| bare images (21): min / mean | **0.999967 / 0.999988** | 0.999967 / 0.999988 | 0.999978 / 0.999995 |
| images + document prompt (21) | **0.999947 / 0.999983** | 0.999947 / 0.999983 | 0.999953 / 0.999990 |
| mixed text+image (16) | **0.999936 / 0.999982** | 0.999936 / 0.999982 | 0.999924 / 0.999986 |
| token ids equal to sentence-transformers | 58 / 58 | 58 / 58 | 58 / 58 |
| text only (60 fidelity texts) vs the text router's vectors | max abs diff 3.3e-8 | same | same |

Text-only inputs give the text build's vectors. Image inputs use the 384–896 buckets. Rerun with the MQA-fold buckets (2026-12-01), the image check gave exactly the same figures (`CHECK ok`, min 0.999936).

Before any Core ML, the fp32 port was checked against sentence-transformers (`vision/probe_mm.py`, float64): token ids 58/58 identical; the resize (torch `F.interpolate`, bicubic, antialiased, on uint8) bit-identical to the reference pixels on all 21 images; end-to-end cosine 1.00000000 at exact length and padded to a bucket. PIL's bicubic resize is up to 2/255 off on at most 0.3% of pixels. In the fp32 port that costs up to 4e-5 cosine per image (min 0.99996); through the served ANE chain it dropped mixed inputs to min 0.99985, against 0.99994 with torch (both on the mini). So the server resizes with torch by default, and every fidelity figure here assumes it; `--resize pil` exists for installs without torch.

### Speed and memory

Vision alone, then end to end (decode, resize, vision, text bucket, document prompt), over the 21 images (`vision/vbench.py`):

| | predict, median | vision images/s | end-to-end images/s | GPU utilisation, mean | peak RSS |
|---|---|---|---|---|---|
| **ANE, batch 1** | **406 ms** | **2.46** | **2.29** | 0.0% | 1.45 GB |
| ANE, batch 2 | 991 ms | 2.02 | 1.82 | 0.0% | 1.59 GB |
| ANE, batch 4 | 2,010 ms | 1.99 | 1.67 | 0.0% | 2.05 GB |
| GPU, batch 1 | 169 ms | 5.93 | 5.08 | 87.0% | 4.49 GB |
| GPU, batch 4 | 658 ms | 6.08 | 4.57 | 90.4% | 4.56 GB |

Batching makes the ANE slower, so the server runs one image at a time. Decoding and resizing take about 5 ms per image on the CPU. The 4-stage chain takes 416 ms per image in the serving path, vs 406 ms for one package.

Through the server (`vision/load_test.py`): 200 text queries alone, then queries every 50 ms for 40 s while another connection posts batches of the 21 images back to back.

| server configuration | query p50 / p90 / p99, idle | **query p50 / p90 / p99 / max while images are embedded** | images/s | GPU mean | RSS: server + vision process |
|---|---|---|---|---|---|
| **vision on the ANE, 4 stages (default)** | 3.8 / 4.4 / 5.2 ms | **49 / 59 / 110 / 121 ms** | 2.19 | 0.0% | 0.88 + 0.54 = 1.42 GB |
| vision on the ANE, one package | 3.8 / 4.3 / 4.9 ms | 353 / 362 / 387 / 389 ms | 2.28 | 0.0% | 0.91 + 0.48 = 1.39 GB |
| vision on the GPU, one package | 3.8 / 3.9 / 4.4 ms | **4.4 / 5.7 / 130 / 204 ms** | **4.98** | 72.8% | 0.89 + 3.07 = 3.96 GB |

Loads: the vision packages compile for the ANE on first load (12.2 s for the single package, 11.8 s for all four stages); a cached load in a fresh process took 0.15 s. In the server, the vision process starts on the first image request: 1.4 s with the packages cached, and the first image request took 1.9 s. The 14 cached text buckets were ready in about 5 s (4.9–5.5 s across the load-test runs). Clean shutdown on SIGTERM took 0.8 s.

On disk: the 4 stage packages are 290 MB together (the single package is also 290 MB), plus `weights/vision_pos_f32.npy` (63 MB). Conversion peaked at 3.3–4.4 GB RSS per stage package and 4.4 GB for the single package (9.0 GB for batch 4).

### On the Mac mini

The same packages (built on the MacBook) on the M4 Mac mini, 2026-11-30:

| | 4 stages on the ANE, torch resize (default) | 4 stages on the ANE, `--resize pil` |
|---|---|---|
| bare images (21): min / mean | 0.999967 / 0.999988 | 0.999967 / 0.999990 |
| images + document prompt (21): min / mean | 0.999947 / 0.999983 | 0.999947 / 0.999982 |
| mixed text+image (16): min / mean | 0.999936 / 0.999982 | **0.999848** / 0.999970 |
| document check: recall@1, MRR | 20 / 20, 1.0 | 20 / 20, 1.0 |
| vision predict, median (4-stage chain) | 500 ms | 483 ms |

With the default torch resize the fidelity is identical to the MacBook's. Single package on the ANE, batch 1 (`vision/vbench.py` with `--resize=pil`; the mini run used a copy of `vbench.py` with the resize backend switched to `pil`, before that option existed): predict median 471 ms, 2.12 images/s vision only, 1.99 images/s end to end, peak RSS 1.32 GB, GPU mean 8.8% (the mini's idle baseline was also 8.8%). The served-path load test (`vision/load_test.py`) was not run on the mini.

### Document images: a first look

10 generated document-like images (three rendered text pages, a form, a timetable, a tall receipt, a slide, and bar, line and pie charts), embedded with the document prompt, and 20 text queries, 2 per image. Some queries are lexical ("council tax"); some need the content ("which tool removes a chain pin", "how warm is London in July").

| | recall@1 | MRR | lowest score of the right page |
|---|---|---|---|
| sentence-transformers fp32 | 20 / 20 | 1.0 | – |
| this ANE path | **20 / 20** | **1.0** | 0.699 |

This is a smoke test, not a retrieval benchmark: 10 visually distinct, cleanly rendered candidates, and no scanned pages or dense multi-column PDFs. A whole page becomes 256–280 soft tokens, so small print on a full A4 page is probably below the resolution (inferred, not measured).

Commands:

```sh
# fidelity through the serving path, plus the document-image check (4 stages; the single package and GPU are the same with other arguments)
bench/lock.sh bench/guard.sh e2e-ne-stages bench/to.sh 900 ../venv/bin/python vision/e2e_ane.py CPU_AND_NE pkg/v/eg2-vision-2520-s0-4.mlmodelc,pkg/v/eg2-vision-2520-s4-8.mlmodelc,pkg/v/eg2-vision-2520-s8-12.mlmodelc,pkg/v/eg2-vision-2520-s12-16.mlmodelc results/e2e-ne-stages.json
bench/lock.sh bench/guard.sh e2e-ne-final bench/to.sh 900 ../venv/bin/python vision/e2e_ane.py CPU_AND_NE pkg/v/eg2-vision-2520.mlmodelc results/e2e-ne-final.json
bench/lock.sh bench/guard.sh e2e-gpu bench/to.sh 900 ../venv/bin/python vision/e2e_ane.py CPU_AND_GPU pkg/v/eg2-vision-2520.mlmodelc results/e2e-gpu.json

# vision speed (batch 2 and 4 need packages converted with --B 2 / --B 4, compiled as pkg/v/eg2-vision-2520-b2.mlmodelc etc.)
bench/lock.sh bench/gpu_sample.sh results/vb-ne-b1.gpu bench/guard.sh vb-ne-b1 bench/to.sh 900 ../venv/bin/python vision/vbench.py CPU_AND_NE pkg/v/eg2-vision-2520.mlmodelc 1 results/vb-ne-b1.json --ref-cu=CPU_ONLY
bench/lock.sh bench/gpu_sample.sh results/vb-gpu-b1.gpu bench/guard.sh vb-gpu-b1 bench/to.sh 900 ../venv/bin/python vision/vbench.py CPU_AND_GPU pkg/v/eg2-vision-2520.mlmodelc 1 results/vb-gpu-b1.json

# the server under image load (starts and stops its own server on port 18096)
bench/lock.sh bench/gpu_sample.sh results/ltF-ane4.gpu bench/to.sh 900 ../venv/bin/python vision/load_test.py ane results/ltF-ane4.json --vision=pkg/v/eg2-vision-2520-s0-4.mlmodelc,pkg/v/eg2-vision-2520-s4-8.mlmodelc,pkg/v/eg2-vision-2520-s8-12.mlmodelc,pkg/v/eg2-vision-2520-s12-16.mlmodelc
bench/lock.sh bench/gpu_sample.sh results/ltF-ane1.gpu bench/to.sh 900 ../venv/bin/python vision/load_test.py ane results/ltF-ane1.json --vision=pkg/v/eg2-vision-2520.mlmodelc
bench/lock.sh bench/gpu_sample.sh results/ltF-gpu1.gpu bench/to.sh 900 ../venv/bin/python vision/load_test.py gpu results/ltF-gpu1.json --vision=pkg/v/eg2-vision-2520.mlmodelc
```

## Known issues

- **Fixed: the 2,048-token bucket was wrong on the ANE with transformers' attention form.** EG2's 4 full-attention layers have 4 query heads and a single key/value head. Written as in transformers (the key/value head `repeat_interleave`d to 4 heads, a `tile` op in Core ML), the S = 2048 bucket gave chunks min 0.956278 and queries min 0.950231 on `CPU_AND_NE` (long docs 0.957–0.976), while the same package was correct on `CPU_ONLY` and `CPU_AND_GPU` with the same compute plan. The cause, isolated in a minimal block ([repro](#repro-the-ane-multi-query-attention-fault), reported as [apple/coremltools#2931](https://github.com/apple/coremltools/issues/2931)): with the repeated key head feeding `softmax(QKᵀ + mask)`, the ANE returns wrong probabilities for query heads 1–3 at some lengths, silently. The lengths depend on the graph: 2016, 2040, 2047 and 2048 (of the lengths tried) in a one-layer slice of this model, 2047–2049, 3072 and 4096 in the minimal block, and only 2048 of the 16 full-model shapes built. The build now uses an **exact multi-query (MQA) fold** in the full-attention layers: the 4 query heads go into the sequence axis, `softmax(q.reshape(1, 1, 4·S, 512) @ kᵀ + mask) @ v`, then back to `[1, 4, S, 512]`. No repeat, the same products and sums (bit-identical to the old form in fp32 PyTorch), and every bucket, 2048 included, passes the ANE check at the same speed ([Precision](#precision-on-the-ane)). The sliding-window layers (4 query / 2 key-value heads) keep the repeat: the same fold there was exact but measured slower (see the Precision section), and those layers never showed the fault. So:
  - every bucket is still validated on the ANE by `bench/build.sh`, and a failing one goes to `pkg/bad/`, never `pkg/c/`;
  - each package records its graph in its Core ML metadata (`eg2.attn=mqa-fold`, `eg2.converter=2`), and **the server loads only buckets with that marker**. Buckets built before the fix have none and are skipped with a warning, so an old 2048 can never be served ([Server](#server)). To upgrade, rebuild them (`mv pkg/c pkg/c-old`, then [Reproduce](#reproduce) step 4 or Quick start step 4);
  - `FLAGS="--attn repeat" bench/build.sh 2048` still builds the old form, into `pkg/repro/` only.
- **Text queries wait while images are embedded on the ANE.** A Core ML predict cannot be interrupted, and the ANE appears to run one program at a time, also across processes (inferred from the latencies below). With the vision tower in one package, a text query waited for the 0.4 s vision predict in flight: p50 353 ms (3.8 ms idle). Split into 4 stage packages of 4 layers, the wait is p50 49 ms, p99 110 ms. 8 stages of 2 layers gave the same p50 (49 ms), so about 50 ms appears to be this Mac's floor for sharing the ANE between processes (inferred; the scheduling is not visible without Apple's tools). If queries must stay at idle latency during bulk image ingestion, run vision on the GPU (`--vision-cu gpu` with the single package): query p50 4.4 ms and 4.98 images/s, but 73% GPU and about 2.5 GB more memory. Or ingest images when queries are rare. Text throughput during image work was not measured.
- **coremltools holds the GIL during `predict()`.** In one process, a vision predict stalled the text worker even with vision on the GPU (query p50 114 ms during image batches; 351 ms with vision on the ANE). The server therefore runs the vision model in a child process (`server/vision_proc.py`), which brought the GPU case to 4.4 ms. `vision/gil_check.py` measures the effect; any further in-process model would need its own process too.
- **One compile hang wedged Core ML.** During the shape sweep around 2048, compiling a 2048 variant with extra folds (`--beta auto:32 --gamma auto:32`) stopped making progress: 0% CPU, with `ANECompilerService` also idle. After that process was stopped, every Core ML load hung, including a cached `.mlmodelc` and `CPU_ONLY`, until `aned` and `ANECompilerService` were stopped with sudo and macOS restarted them. It did not recur in the later runs of this study. So every compile and load in these scripts runs under a hard time limit (`bench/to.sh`), builds record and skip failed shapes, and building and validating should happen away from a serving process.
- **Inputs over 4,096 tokens.** The largest bucket is 4,096 tokens; the model itself takes 8,192. The benchmark router truncates longer inputs to 4,096 tokens: the 6,063- and 8,000-token docs then had cosine 0.9699 and 0.9706 to their full-length reference. The server does not truncate: an item over the largest bucket gets a 400 that names it, so the client must chunk it (or send it to llama.cpp). An 8,192 bucket was not built: at 4,096 the ANE (4,695 tok/s at a full bucket) is already slower than llama.cpp on the long docs on the M4 Pro.
- **First load compiles every bucket for the ANE.** For 13 text buckets that took 235 s on the M4 Pro; then 0.06–0.08 s per bucket from the cache. Keep the server resident.
- **The persistent input buffer workaround** for the coremltools idle-time crash (see [Known issues](../docs/embeddinggemma-300m.md#known-issues) on the EmbeddingGemma-300M page) is used here too, for the text buckets and the vision stages.

## Precision on the ANE

EG2 is a Gemma-4-family model and differs from EG-300M in ways that matter for fp16: a per-layer `layer_scalar` keeps the residual stream at most 475 (EG-300M reached 155k), and the MLP's `gelu(gate)·up` is 6–118 instead of about 0.5. The port (`bench/eg2_ane.py`) follows transformers 5.24.1 `EmbeddingGemma2TextModel`: Gemma-4 RMSNorm (`·w`, no `1+w`), q/k norms with weight and a v norm without, attention scaling 1.0, a bidirectional sliding window of |q−k| ≤ 512, 4 full-attention layers (5, 11, 17, 23) with 512-wide heads, per-layer embeddings (PLE) with their own gated residual block, then the projection to 768, mean pooling and L2. In fp32 it matches sentence-transformers at cosine ≥ 0.9999999 on the 60 fidelity texts and 1.000000 on the long docs (`bench/probe.py`).

The packages take `embeds` (fp16 `[1, S, 512]`, raw rows of the embedding table, gathered by the client from `weights/embed_f16.npy`) plus `attention_mask`. That keeps the 268 MB table out of every bucket: about 275 MB per `.mlmodelc` instead of 521 MB, with identical fidelity.

Ablation on the 512 bucket: ANE vs the exact fp32 graph on the same input, 60 fidelity texts (`bench/ablate.sh`):

| graph (`bench/convert.py` flags) | chunks min / mean, queries min |
|---|---|
| native `gelu` op: `--ps none --gelu op` | 0.999969 / 0.999977, 0.999972 |
| **explicit GELU-tanh (default):** `--ps none --gelu tanh` | **0.999995 / 0.999996, 0.999993** |
| norm prescale, native `gelu`: `--ps auto:16 --gelu op` | 0.999969 / 0.999977, 0.999972 |
| norm prescale, explicit GELU: `--ps auto:64 --gelu tanh` | 0.999995 / 0.999996, 0.999993 |
| + per-layer power-of-two folds on `up_proj` (β) and the PLE input (γ): `--ps auto:16 --gelu tanh --beta auto:32 --gamma auto:32` | 0.999995 / 0.999997, 0.999994 |
| gather inside the graph: `--emb ids` | 0.999995 / 0.999996, 0.999993 |

The fp16 simulation in `bench/probe.py` predicts that x² inside several norms overflows; the ANE results show no effect from a prescale that prevents it. The β/γ folds and the residual scale (`--alpha`) are implemented, exact in real arithmetic, and off by default. The calibration texts for any fold are corpus chunks 50–64, which are in neither the fidelity set nor the long docs.

Per-bucket validation on the ANE, vs the exact fp32 graph on the same padded or truncated input (`bench/diag.py CPU_AND_NE`, the check `bench/build.sh` runs on every bucket). "Repeat" is the build before the MQA fold (transformers' attention form); "MQA fold" is the current build of all 15 buckets (2026-12-01):

| bucket | repeat: chunks min / queries min | MQA fold: chunks min / queries min |
|---|---|---|
| 64 | 0.999990 / 0.999993 | 0.999990 / 0.999993 |
| 384 | 0.999992 / 0.999993 | 0.999992 / 0.999993 |
| 512, 640, 768, 896, 1024, 1152, 1280, 1536 | 0.999995 / 0.999993 each | 0.999995 / 0.999993 each |
| 1792, 2304, 3072, 4096 | 0.999995 / 0.999993 each | 0.999995 / 0.999993 each |
| **2048** | **0.956278 / 0.950231** (long docs 0.957–0.976) | **0.999995 / 0.999993** |

Long docs, vs the exact fp32 graph on the same truncated input: repeat form ≥ 0.999995 at 1536, ≥ 0.999987 at 1792, 2304, 2560 and 3072 (2560 was built only for the sweep), ≥ 0.999979 at 4096; MQA fold: the sweep below, and min 0.999985 against sentence-transformers through the 15-bucket router for the docs up to 4,000 tokens (as before).

Across the old fault window, extra MQA-fold shapes built only for this check (`bench/sweep_mqa.sh 1920 1984 2016 2048 2080 2112`, never served) all pass: chunks min 0.999995 and queries min 0.999993 at each of 1920, 1984, 2016, 2048, 2080 and 2112, and the 8 long docs, truncated to the shape, 0.999993–0.999997 against the exact fp32 graph (0.999996–0.999997 against sentence-transformers for the docs that fit).

The fold changes only the full-attention layers. In fp32 PyTorch it is bit-identical to the repeat form on the 60 fidelity texts (max |difference| 0, cosine to sentence-transformers ≥ 0.9999999 for both; `bench/fp32_forms.py`). The sliding-window layers (4 query heads, 2 key/value heads) were also tried folded, two ways, both exact and both correct on the ANE at 512, 1024 and 2048; both were slower at some shapes (median of 3 runs of 15 predicts, `bench/bucket_lat.py`), so they keep the repeat:

| full-bucket ms per predict | 512 | 1024 | 2048 |
|---|---|---|---|
| repeat everywhere (the old build) | 32.0 | 76.5 | 210.3 |
| **MQA fold in the full layers only (the build)** | **31.6** | **76.2** | **206.3** |
| + sliding layers folded, window mask stacked as a constant `[2S, S]` | 32.0 | 80.6 | 210.5 |
| + sliding layers folded, mask added per head through a reshape (a separate run, in which the first two rows gave 32.0 / 31.6 at 512 and 211.2 / 207.2 at 2048) | 31.4 | – | 218.8 |

### Repro: the ANE multi-query attention fault

`repro/ane_mqa_softmax_repro.py` is a standalone script (numpy, torch and coremltools only; seeded random weights, no model files). It builds one fp16 block: `q = Linear(512 → 4·512)` as `[1, 4, S, 512]` and `k = Linear(512 → 512)` as `[1, 1, S, 512]`, each with an RMSNorm and weight, `k` repeated to 4 heads, then `softmax(q @ kᵀ + pad_mask)` with 469 of the S positions valid. It prints, per head, the minimum over the valid query rows of the cosine between the device output and torch fp32.

```sh
../venv/bin/python repro/ane_mqa_softmax_repro.py 2048 CPU_AND_NE repeat   # S, compute units, variant (repeat | mqa)
```

| S | compute units | variant | per-head min row cosine vs fp32 |
|---|---|---|---|
| 2048 | `CPU_AND_NE` | repeat | **0.999993, 0.000033, 0.000042, 0.000033** |
| 2048 | `CPU_ONLY` | repeat | 0.999532, 0.999496, 0.999446, 0.999273 |
| 2048 | `CPU_AND_GPU` | repeat | 0.999996, 0.999997, 0.999996, 0.999996 |
| 2048 | `CPU_AND_NE` | mqa (the fold) | 0.999993, 0.999991, 0.999989, 0.999992 |
| 1024, 1792, 1984, 2016 | `CPU_AND_NE` | repeat | 0.999993, 0.999991, 0.999989, 0.999992 each |
| 2047 | `CPU_AND_NE` | repeat | **0.999993, 0.000013, 0.000019, 0.000001** |
| 2049 | `CPU_AND_NE` | repeat | **0.999993, 0.000056, 0.000039, 0.000013** |
| 3072 | `CPU_AND_NE` | repeat | **0.999993, 0.000030, 0.000019, 0.000021** |
| 4096 | `CPU_AND_NE` | repeat | **0.999993, 0.000008, 0.000025, 0.000021** |
| 4096 | `CPU_AND_NE` | mqa (the fold) | 0.999993, 0.999991, 0.999989, 0.999992 |

Head 0 is always right; heads 1–3 are unrelated to the reference, with no error or warning. The wrong cosines vary from run to run, between about 1e-6 and 6e-5; the correct ones repeat exactly. At S = 2048 the compute plan puts every compute op, the `tile` included, on the ANE, and one input `cast` on the CPU. Measured on the M4 Pro below (macOS 27.2.1, coremltools 9.0, torch 2.15.0), one process per run; not tested on other Macs or macOS versions. In a one-layer slice of the model, the attention inputs themselves (q, k, v and the raw scores) were still correct at 2048; only the probabilities after `+ mask` and `softmax` were wrong, and the same ops fed with q, k, v as model inputs were correct. So the fault needs the computed, repeated key head in the graph; why is not known. The same script and results are in [apple/coremltools#2931](https://github.com/apple/coremltools/issues/2931).

### The vision tower

16 layers, width 768, 12 heads of 64, 2-D RoPE, no final norm; a 3×3 average pool to at most 280 soft tokens, then a weightless RMSNorm and a projection to 512 (`vision/eg2_vision.py`, from transformers 5.24.1 `Gemma4VisionModel` and `EmbeddingGemma2MultimodalEmbedder`). The processor resizes every image, small ones upscaled, to the largest grid of 48-pixel blocks within 2,520 16×16 patches. There are 521 distinct grids, but the patch count hardly varies: over 20,000 random images with aspect ratios from 1:8 to 8:1, the grid fills 82–100% of 2,520 patches (median 93%; `vision/resize_stats.py`). So there is one fixed 2,520-patch shape with a patch mask. The client orders patches so each 3×3 pool block is contiguous; pooling is then a reshape and a mean. This is exact, because attention is permutation-equivariant once RoPE and position embeddings are per patch. The client also sends the 2-D RoPE cos/sin and the summed position embeddings.

Soft tokens go into the text sequence at the `<|image|>` slots without scaling; the text bucket then runs unchanged. There is no image-specific attention mask and the positions are plain 0..S−1, as in the reference.

Only explicit GELU-tanh is applied. Its effect is small here: on the ANE it lifts bare images to min 0.999968 from 0.999946 with the `gelu` op, leaves images with the document prompt unchanged (0.999946 vs 0.999945), and costs about 5% speed (417 vs 398 ms per predict). A residual scale of 1/4 or 1/16 changed nothing measurable. The error appears in layers 9–16 (flattened soft tokens vs fp32: 0.999999 after 4 layers, 0.999995 after 8, 0.999937 after 12, 0.999329 after 16). The same package on the GPU gives the same order of error, so what remains looks like plain fp16 rounding in a residual stream of about 1,000. The worst single soft token (0.947, on a flat gray gradient) averages out in the embedding. A per-token use, such as a late-interaction index, would see it.

Each stage package places 398–408 ops on the ANE and 1 `cast` on the CPU (`vision/plan.py`).

## Reproduce

On Apple silicon, from `eg2/`.

1. **Environment** (Python 3.12):
   ```sh
   python3.12 -m venv ../venv && ../venv/bin/pip install -r ../requirements.txt -r requirements.txt
   ```
   The study ran the sentence-transformers reference in a second venv with the same versions plus torchvision.
2. **Weights.** `google/embeddinggemma-2` is not gated, so no login is needed (an `HF_TOKEN` is optional; it only raises Hugging Face's rate limits). Its model card gives the licence as Apache 2.0 and asks deployments to follow the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy) ([Licence](#licence)). Then:
   ```sh
   ../venv/bin/python bench/prepare_weights.py
   ```
   It downloads the model at revision `914f7f89142e33e77833254d9c9b90c3cef7303b` into the Hugging Face cache (or reads a local snapshot named by `EG2_HF`) and writes `weights/`: the text backbone, `tokenizer.json`, the fp16 embedding table, the vision weights and the vision position table (about 1.2 GB). Nothing there goes into git.
3. **Reference vectors and token lists** for the text sets:
   ```sh
   bench/guard.sh ref-st ../venv/bin/python bench/ref_st.py    # results/ref-fid.vec.npy, ref-long.vec.npy, tokens.json
   ```
4. **Build the text buckets** (each is converted, compiled, then validated on the ANE):
   ```sh
   bench/lock.sh bench/build.sh 64 384 512 640 768 896 1024 1152 1280 1536 1792 2048 2304 3072 4096
   ```
   **Upgrading from a build before the fold:** `mv pkg/c pkg/c-old`, then run the step 4 command above; delete `pkg/c-old` once the new buckets have passed. (`bench/build.sh` also moves any unmarked bucket it finds in `pkg/c/` to `pkg/old/` and rebuilds it, instead of skipping it as already built.)
   Per bucket: 27–37 s to convert and compile for 64–1280 (73 s just to convert 4096), 3.2–6.4 GB peak RSS for 64–1280 and 8.3 GB for 4096, plus the validation run. The 15 buckets take 4.0 GB on disk; the ten up to 1536 take 2.6 GB. The rebuild of all 15 with the MQA fold took 35–276 s per bucket including the check (`results/build-mqa.txt`). The validation's first load is also the bucket's ANE compile. Failures are listed in `results/build-failed.txt`. To serve only up to 1,536 tokens, build the first ten.
5. **Optional: the 2048 repro.** `FLAGS="--attn repeat" bench/lock.sh bench/build.sh 2048` builds the old attention form into `pkg/repro/`, unvalidated (the server would refuse it: no `mqa-fold` marker); then `bench/lock.sh bench/to.sh 900 ../venv/bin/python bench/diag.py CPU_AND_NE pkg/repro/eg2-2048.mlmodelc:2048 --sets=fid,long` (and `CPU_ONLY`, `CPU_AND_GPU`). `bench/sweep_long.sh` builds shapes around it into `pkg/sw/` with the current default graph, and `bench/sweep_mqa.sh` builds and checks the MQA-fold shapes across the old fault window into `pkg/sw2/`. `bench/fp32_forms.py` checks that both attention forms match sentence-transformers in fp32 and each other bit for bit. The minimal block repro is under [Repro](#repro-the-ane-multi-query-attention-fault).
6. **Benchmark:** the commands under [Results: text](#results-text).
7. **llama.cpp baseline (optional).** Extract the official `llama-b12774-bin-macos-arm64.tar.gz` so that `../bin/llama-b12774/llama-server` exists (as for the EG-300M baseline). Put `embeddinggemma-2-Q8_0.gguf` from `ggml-org/embeddinggemma-2-GGUF` (revision `6ea3e3a3`; 309,855,456 bytes, sha256 `2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135`) in `../models/`. Then `bench/lcpp_serve.sh lcpp-eg2-q8`.
8. **Images.**
   ```sh
   ../venv/bin/python vision/make_images.py                                       # vision/data/ (not in git)
   bench/guard.sh ref-mm ../venv/bin/python vision/ref_mm.py results/vision-ref     # sentence-transformers fp32 reference
   bench/guard.sh probe-mm-f64 ../venv/bin/python vision/probe_mm.py results/vision-ref   # fp32 port check (optional)
   bench/lock.sh vision/build_vision.sh                                           # pkg/v/: 4 stages + single package
   ```
   `make_images.py` draws 19 images with Pillow (the results used Pillow 13.0.0; with that version the files were byte-identical on a rerun). With scikit-learn installed it also copies scikit-learn's two CC BY 2.0 sample photos; without it, the cases that use them are skipped, which leaves 19 images and fewer cases than the 58 above. Then validate the vision packages on the ANE before serving them: `bench/lock.sh bench/to.sh 900 ../venv/bin/python vision/diag_vision.py CPU_AND_NE pkg/v/eg2-vision-2520.mlmodelc` and the `e2e_ane.py` commands above. `diag_vision.py` and the conversion self-check need the reference pixels that `ref_mm.py` writes.
9. **Another Mac.** Copy `eg2/` with `pkg/c/` (and `pkg/v/`), `weights/embed_f16.npy`, `weights/tokenizer.json` and `weights/vision_pos_f32.npy`; for the benchmarks also `results/tokens.json` and `results/ref-*.vec.npy`. Only coremltools, numpy, tokenizers and Pillow (plus torch for the default image resize) are needed there. Copy only buckets built with the current `bench/build.sh` (the server skips older ones; see [Server](#server)). The first load compiles every bucket for that machine's ANE. `bench/mini_run.sh` holds the steps used on a 16 GB Mac.

`bench/guard.sh`, `bench/guard_mini.sh` and `bench/gpu_sample.sh` are the same helpers as for EG-300M (memory guard and GPU sampler). `bench/to.sh SECONDS CMD` runs a command under a hard time limit. `bench/lock.sh CMD` holds a lock directory (`eg2/.ane-lock`, or `ANE_LOCK`) so that two ANE jobs never overlap.

## Server

```sh
../venv/bin/python server/eg2_server.py --text-models pkg/c --weights weights --port 8096 \
  --vision-model pkg/v/eg2-vision-2520-s0-4.mlmodelc,pkg/v/eg2-vision-2520-s4-8.mlmodelc,pkg/v/eg2-vision-2520-s8-12.mlmodelc,pkg/v/eg2-vision-2520-s12-16.mlmodelc
# vision on the GPU instead (idle-level query latency during image work; 73% GPU and about 2.5 GB more memory):
#   --vision-model pkg/v/eg2-vision-2520.mlmodelc --vision-cu gpu
# without --vision-model it is a text-only server
curl -s http://127.0.0.1:8096/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input": "how do I run the tests", "prompt": "query"}'
```

It loads every `eg2-<S>.mlmodelc` in `--text-models` that carries the build marker, with `CPU_AND_NE` set explicitly, and warms each one. **Marker rule:** `bench/convert.py` writes `eg2.attn`, `eg2.converter` and `eg2.seq` into each package's Core ML metadata, and the server reads them from the compiled bundle (`coremldata.bin`) before loading. A bucket is served only with `eg2.attn=mqa-fold` and `eg2.converter` ≥ 2, i.e. built with the [MQA fold](#known-issues). Any other bucket is skipped with a warning in the log and listed in `/health` as `skipped_buckets`; if none is left, the server exits with an error. `--allow-unmarked-buckets` also loads buckets that have no marker at all (built before the fix), with a warning each, except an unmarked bucket near 2048 (1985–2112 tokens), which is never loaded; a bucket with a different marker (for example `eg2.attn=repeat`) is never loaded. The marker check fails closed: a missing, unreadable, truncated or unparseable `coremldata.bin` counts as no marker. The warning for a skipped bucket says to move it out of `--text-models` and rebuild it with `bench/build.sh`. `GET /health` returns 503 until then. It uses the standard library HTTP server plus numpy, coremltools, tokenizers and Pillow (and torch for the default resize). It listens on `127.0.0.1` and has no authentication or TLS.

**Endpoints:** `POST /v1/embeddings` (also `/embeddings`), `GET /v1/models`, `GET /health`, `GET /metrics` (Prometheus text).

**`input`** is a string, an object, or a list of them; each item is one embedding:

| item | meaning |
|---|---|
| `"text"` | text only |
| `{"image": IMG}` | one image |
| `{"text": "...", "image": IMG}` | text and image, **in the key order given** (as sentence-transformers' dict input) |
| `{"content": [PART, ...]}` or a bare `[PART, ...]` | any ordered mix of `{"type": "text", "text": ...}`, `{"type": "image", "image": IMG}` and `{"type": "image_url", "image_url": {"url": "data:..."}}` |

`IMG` is base64 image bytes or a base64 `data:` URL. **URLs are never fetched:** anything that starts with `scheme://` gets a 400, `image_url` must be a `data:` URL, and nothing is ever opened as a file path.

**Multipart upload:** `multipart/form-data`, where each file part is one image input and each part named `input` is one text input, in body order. The fields `prompt`, `dimensions`, `encoding_format`, `model` and `truncate` (`true`/`false`) are accepted as form fields.

**Prompts.** EmbeddingGemma expects a task prefix: `task: search result | query: ` on queries and `title: none | text: ` on documents. Without it the vectors are still produced, but they are not the ones the model was trained to compare. The prompt is prepended to every item, as sentence-transformers' `prompt=` does (`encode_document(image)` corresponds to the document prompt). The server picks it in this order:
1. the request's `prompt`: `"query"`, `"document"`, `"none"` or `""` (explicitly no prompt), or any other literal string;
2. else the `model` alias: `"embeddinggemma-2-query"` selects the query prompt, `"embeddinggemma-2-document"` the document prompt (both listed in `GET /v1/models`, with a `prompt` field);
3. else `--default-prompt query|document|none|<literal>` (default `none`).

With no flag and any other model name (such as the default `embeddinggemma-2-ane`), nothing is added, as before and as in the EG-300M server. The aliases let a plain OpenAI-style client, which sends only `model` and `input`, get the right prompt per call: point its query side at `embeddinggemma-2-query` and its indexing side at `embeddinggemma-2-document`.

**Prefix guard:** if an item starts with text that already has an EmbeddingGemma prefix, that is `task: <anything> | query: ` or `title: <anything on one line> | text: ` (case-sensitive, at the very start), no prompt is added to it, from any of the three sources. This stops double prefixes when a client formats its own text (qmd's `embeddinggemma` format sends `title: <title> | text: <chunk>`). It looks only at a leading text part: an item that starts with an image always gets the prompt. `--no-prefix-guard` turns the rule off (the prompt is then always prepended, as before this option existed).

**Options per request:**
- `prompt`: see above.
- `dimensions`: 768, 512, 256 or 128 (Matryoshka; truncated, then renormalised).
- `encoding_format`: `float` or `base64` (little-endian float32).
- `truncate`: `false` (default) or `true`. With `true`, a text-only item longer than the largest bucket is **cut** to that bucket's length (its first tokens and the closing `<eos>`; the rest of the text is dropped and not embedded) instead of getting a 400. This is truncation, not splitting: to embed all of a long text, chunk it on the client. Items with images are never truncated (400). `usage.prompt_tokens` counts the tokens actually embedded.
- `model` is echoed back; it also selects a prompt alias (above).

The response has the OpenAI shape, with `usage.prompt_tokens` / `total_tokens` (an image counts as its soft tokens plus 2 markers, 237–282 tokens) and `usage.images`.

**Limits** (400 beyond them): `--max-images` 64 per request, `--max-images-per-input` 8, the largest bucket per item (4,096 tokens with the 15-bucket set; `"truncate": true` cuts a text-only item to it instead), `--max-inputs` 2,048 (JSON items or multipart parts), `--max-body-mb` 64, and 64 megapixels per decoded image. Images are decoded only as PNG, JPEG, WebP, GIF, BMP or TIFF; anything else, including EPS, is a 400 and no other Pillow plugin is used. Malformed bodies (invalid or too deeply nested JSON, non-UTF-8 form fields) are a 400; an unexpected server error is a 500, never a dropped connection. `--max-queue` (256) bounds accepted requests (503 beyond it); a request takes its slot before its images are decoded and resized, so the limit also bounds that memory. Content-Length is required; chunked bodies are refused. If the vision worker stops, queued image requests and new ones get 503 while text keeps working.

**Scheduling:**
- A text worker owns the text buckets. Its high-priority lane takes text-only requests in round-robin slices of `--slice` (8) inputs. Its low-priority lane takes the text stage of image requests; it runs when the high lane is empty, or once after every `--low-every` (4) high slices while it waits.
- A vision worker runs one image per turn, round-robin across image requests, in a child process. The child starts on the first image and stops after `--vision-idle-s` (600) without image work, which frees its memory (0 keeps it). A vision failure fails only that request; a dead or hung child is restarted on the next image.
- SIGTERM or SIGINT: new requests get 503; accepted ones finish (up to `--drain-s`, 60 s), vision first, then text.

### Tests

```sh
../venv/bin/python -m unittest tests.test_eg2_stub -v
EG2_REAL=1 bench/lock.sh bench/to.sh 1200 ../venv/bin/python -m unittest tests.test_eg2_real -v
```

`tests/test_eg2_stub.py` replaces the models with stubs (no Core ML): text predicts sleep 5 ms, vision predicts 150 ms. It checks that a text query during an 8-image batch finishes in well under one vision predict, that the low lane is not starved, round-robin across image requests, lazy load and idle unload, failure isolation, shutdown drain, and the HTTP edges: text, image, mixed, content parts and `image_url`; key order and prompt placement in the token ids; URLs refused; bad base64 and undecodable images; image limits; RGBA, grayscale and 3×2-pixel images; multipart; the token limit; Content-Length edges; 503 at `--max-queue`; `/health`, `/v1/models` and 404; `--max-inputs` on multipart; non-UTF-8 form fields, deeply nested JSON, and EPS or unknown image formats (400); an unexpected error (500, with the request slot held during decoding and released after); a vision worker that dies (its jobs get 503, new image work is refused, text still works); submits after shutdown has started; and the prompt rules: the order request `prompt` > model alias > `--default-prompt`, the unchanged default, the prefix guard (on and off, leading text part only), `truncate` (JSON and multipart, text-only, JSON `null` as the default), the prefix guard with no space after `query:` or `text:`, the aliases in `/v1/models` (also when `--model-name` is itself an alias), and the build-marker rule (marked buckets are served, 2048 included; unmarked or other-form buckets are skipped; `--allow-unmarked-buckets` never loads an unmarked bucket of 1985–2112 tokens; junk or truncated metadata fails closed). The HTTP cases need `weights/tokenizer.json` (step 2) or `EG2_TOKENIZER=<path>`; without it they are skipped. On the M4 Pro all 30 passed in 8.9 s in the fresh-clone run (2026-11-30, after the prompt options were added; 24 before them in 7.8 s), and all 35 in 8.2 s after the review fixes and the marker tests (2026-12-01); the text query during the image batch took 6–8 ms.

`tests/test_eg2_real.py` runs the real buckets and the 4-stage vision chain on the ANE, over HTTP, against the references: the 60 text fidelity texts vs the text router's vectors (min cosine 0.999999937 on the M4 Pro), 21 images with the document prompt (min 0.999947), 16 mixed inputs (min 0.999936), the dict shorthand, multipart vs JSON, and `/health` (every served bucket carries the `mqa-fold` marker, none skipped). All 5 passed in 31 s with the 14-bucket set, and in 30 s with the 15-bucket MQA-fold set (2026-12-01). Without `EG2_REAL=1`, or with any built file missing, every test is skipped.

## Files

| path | what |
|---|---|
| `bench/eg2_ane.py` | the text model re-implemented for tracing: masks, PLE, the optional folds, the fp16 simulation, the corpus sets |
| `bench/prepare_weights.py` | extracts the weights, tokenizer, embedding table and vision tables from the checkpoint into `weights/` |
| `bench/convert.py`, `bench/compile.py`, `bench/build.sh` | one bucket per conversion; compile to `.mlmodelc`; build + per-bucket ANE validation |
| `bench/ane_bench.py`, `bench/bucket_lat.py` | bucket router benchmark (fidelity, throughput, query latency, `--plan`); per-bucket latency and load time |
| `bench/diag.py`, `bench/probe.py`, `bench/ablate.sh`, `bench/sweep_long.sh`, `bench/sweep_mqa.sh`, `bench/longcheck.sh`, `bench/fp32_forms.py` | ANE vs fp32 per bucket; fp32 exactness, activation ranges and fp16 simulation; the ablation; the shape sweeps around 2048 (repeat form, MQA fold); the fp32 check of the attention forms |
| `repro/ane_mqa_softmax_repro.py` | standalone minimal repro of the ANE multi-query attention fault and the fold |
| `bench/ref_st.py` | sentence-transformers fp32 reference vectors and token lists |
| `bench/run_rest.sh`, `bench/mini_run.sh` | the router, reload, latency and validation runs; the steps used on a 16 GB Mac |
| `bench/lcpp_serve.sh`, `bench/lcpp_bench.py` | llama.cpp baseline over HTTP |
| `bench/lock.sh`, `bench/to.sh`, `bench/guard.sh`, `bench/guard_mini.sh`, `bench/gpu_sample.sh` | ANE lock, time limit, memory guards, GPU sampler |
| `vision/eg2_vision.py`, `vision/convert_vision.py`, `vision/build_vision.sh` | the vision tower re-implemented; its conversion (`--stage lo:hi`, `--B`); the stage and single-package build |
| `vision/ref_mm.py`, `vision/probe_mm.py`, `vision/diag_vision.py`, `vision/plan.py` | reference, fp32 port check, ANE vs fp32, compute plan |
| `vision/e2e_ane.py`, `vision/vbench.py`, `vision/load_test.py` | serving-path fidelity and document check, vision speed, server under load |
| `vision/gil_check.py`, `vision/switch_check.py`, `vision/contend_check.py` | GIL, ANE program switch, and cross-process ANE contention checks |
| `vision/make_images.py`, `vision/cases.py`, `vision/resize_stats.py` | the test images, the test cases, the bucket-design statistics |
| `server/eg2_server.py`, `server/eg2_mm.py`, `server/vision_proc.py` | the server, its numpy/Pillow runtime (preprocessing, soft-token injection, stage chain), the vision child process |
| `tests/test_eg2_stub.py`, `tests/test_eg2_real.py` | stubbed scheduling and HTTP tests; real-model tests |
| `requirements.txt` | the extra packages for this directory |

## Licence

The code is Apache-2.0, as the rest of the repo (`../LICENSE`); `../NOTICE` lists the parts that come from elsewhere. The EmbeddingGemma 2 weights are not included. Per the model card of `google/embeddinggemma-2` at the pinned revision, they are under the Apache License 2.0 (`license: apache-2.0`; the card's licence link is Google's [Gemma 4 licence page](https://ai.google.dev/gemma/docs/gemma_4_license)), and the card says deployments must adhere to the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy). The files in `weights/`, the reference vectors and the Core ML models you build are derived from those Apache-2.0 weights: if you share them, keep Google's licence and attribution notices with them. This differs from EmbeddingGemma-300M, whose weights are under the Gemma Terms of Use ([its licence section](../docs/embeddinggemma-300m.md#licence)). No test image is in the repo; `../data/THIRD_PARTY.md` lists the sources of the two optional scikit-learn photos.
