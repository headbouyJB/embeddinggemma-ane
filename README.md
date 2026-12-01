# embeddinggemma-ane

Run Google's EmbeddingGemma embedding models on the Apple Neural Engine (ANE), in fp16, each with an OpenAI-compatible `/v1/embeddings` server you can point an agent's memory or a search tool at. On the ANE the GPU stays free for other work. Two models are supported:

| | [EmbeddingGemma 2](eg2/README.md) | [EmbeddingGemma-300M](docs/embeddinggemma-300m.md) |
|---|---|---|
| Inputs | text, images, and mixed text+image | text |
| Longest input | 4,096 tokens (15 buckets; the default 10 stop at 1,536) | 1,536 tokens (10 buckets; a 2,048 bucket is optional) |
| Vector size | 768, or 512 / 256 / 128 (Matryoshka) | 768, or 512 / 256 / 128 (Matryoshka) |
| Fidelity to fp32, chunks min | 0.999995 (llama.cpp Q8_0: 0.999889); images with the document prompt 0.999947, mixed text+image 0.999936 | 0.999872 (llama.cpp Q8_0: 0.999609) |
| MacBook Pro, M4 Pro: text | 13,764 tok/s (llama.cpp Q8_0: 10,763), query 3.35 ms | 20,467 tok/s (llama.cpp Q8_0: 16,804), query 2.37 ms |
| Mac mini, M4: text | 11,835 tok/s (llama.cpp Q8_0: 5,621), query 4.99 ms ¹ | 19,458 tok/s (llama.cpp Q8_0: 8,879), query 3.70 ms |
| Images | about 2.2–2.3 images/s end to end on the ANE (M4 Pro), 2.0 on the mini (one package); 5.1 with vision on the GPU (M4 Pro). Text queries wait about 49 ms (p50) while images are embedded on the ANE | – |
| Server | `eg2/server/eg2_server.py`, port 8096. The model names `embeddinggemma-2-query` and `embeddinggemma-2-document` add the retrieval prompts | `server/ane_server.py`, port 8095. The client adds the prompts |
| Weights | Apache 2.0, not gated ([Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy) applies) | [Gemma Terms of Use](https://ai.google.dev/gemma/terms) |

Text throughput is the first 64 benchmark chunks, one at a time; queries are in-process medians. GPU use stayed at the idle level in the ANE runs. ¹ Measured on the mini with buckets from before the [2,048-token fix](eg2/README.md#known-issues); the fixed build gave bit-identical vectors and the same speed within 2% on the MacBook, so these figures should carry over (not re-measured).

**Which one?** For a new index, EmbeddingGemma 2: it takes images and inputs up to 4,096 tokens, its server can add the prompts for you (use the `embeddinggemma-2-query` / `-document` model names), and its weights are Apache 2.0. EmbeddingGemma-300M is faster on text: about 1.5–1.6× the tokens per second and quicker queries on both Macs. This repo measures fidelity and speed, not retrieval quality. Vectors from the two models are different spaces: pick one per index.

## Quick start

- **EmbeddingGemma 2:** [Quick start: just the server](eg2/README.md#quick-start-just-the-server), then [Point an agent's memory system at it](eg2/README.md#point-an-agents-memory-system-at-it). Details: [`eg2/README.md`](eg2/README.md).
- **EmbeddingGemma-300M:** [Reproduce](docs/embeddinggemma-300m.md#reproduce) steps 1–4, then [Server](docs/embeddinggemma-300m.md#server). Details: [`docs/embeddinggemma-300m.md`](docs/embeddinggemma-300m.md).

You need an Apple silicon Mac and Python 3.12. The repo has **no weights and no converted models**: you download the weights yourself and build the models on your Mac (each model's page gives the build time, memory and disk).

## How it works

Both builds work the same way:

- **Fixed-length buckets.** Each model is converted into a set of Core ML models of fixed input lengths. A small router pads each input to the smallest bucket that fits and passes an attention mask. On our chunks, padding costs about 10–11% with the default bucket sets.
- **fp16 fixes, each exact in real arithmetic.** A straight port loses precision on the ANE. EmbeddingGemma-300M needs three graph rewrites ([details](docs/embeddinggemma-300m.md#what-loses-precision-on-the-ane-and-the-fixes)); EmbeddingGemma 2 needs one, plus an exact rewrite of its attention to avoid an ANE fault ([details](eg2/README.md#precision-on-the-ane)).
- **Checked on the ANE, not assumed.** EmbeddingGemma 2's build checks every bucket on the ANE against fp32 and serves only buckets that pass; for EmbeddingGemma-300M the benchmark measures fidelity on the ANE against sentence-transformers fp32 ([Results](docs/embeddinggemma-300m.md#results)).
- **A small Python server** owns the models, queues requests and returns L2-normalised vectors in the OpenAI shape.

## What we learned about the ANE

These come from both builds. Where only the EmbeddingGemma-300M build was tested, the bullet says so.

- **Set `CPU_AND_NE` explicitly** (both servers do). With `ALL`, Core ML ran EmbeddingGemma-300M on the GPU (not re-tested with EmbeddingGemma 2): a query took 7 ms instead of 2.4 ms, and memory reached 14.8 GB ([table](docs/embeddinggemma-300m.md#results)).
- **Flexible input shapes fall back to the CPU.** With EmbeddingGemma-300M, `EnumeratedShapes` put every op on the CPU, and `RangeDim` ran at CPU speed even though the compute plan claimed the ANE; hence the fixed buckets ([Limits](docs/embeddinggemma-300m.md#limits)).
- **The first load compiles every bucket for the ANE,** which takes minutes; after that a restart takes seconds. Keep the server running, and serve per-bucket `.mlmodelc` files: a multifunction package was never cached (tested with EmbeddingGemma-300M).
- **The ANE can be silently wrong.** Its native `gelu` op loses precision ([apple/coremltools#2930](https://github.com/apple/coremltools/issues/2930)), and a multi-query attention block returned wrong probabilities at some lengths ([apple/coremltools#2931](https://github.com/apple/coremltools/issues/2931)). So measure fidelity on the ANE itself, not on the CPU or GPU; the EmbeddingGemma 2 build does this for every bucket before it can be served.
- **A crash with several models loaded** (seen with EmbeddingGemma-300M), from Core ML freeing input buffers in the background; both servers keep persistent input buffers to avoid it ([Known issues](docs/embeddinggemma-300m.md#known-issues)).
- **Run a launchd service from outside `~/Documents`, `~/Desktop` and `~/Downloads`.** macOS privacy controls block a background service that reads those folders ([Run as a service](docs/embeddinggemma-300m.md#run-as-a-service-launchd)).

[`PORTING.md`](PORTING.md) turns these lessons into a guide for other NPUs (OpenVINO, QNN, Ryzen AI) and other embedding models.

## Repository layout

| path | what |
|---|---|
| `eg2/` | EmbeddingGemma 2: conversion (text and vision), server, tests, repro of the attention fault ([`eg2/README.md`](eg2/README.md)) |
| `bench/`, `server/`, `tests/`, `repro/` | EmbeddingGemma-300M: conversion and benchmarks, server, tests, repro of the `gelu` precision loss ([`docs/embeddinggemma-300m.md`](docs/embeddinggemma-300m.md#files)) |
| `deploy/` | launchd templates: `com.example.embeddinggemma2-ane.plist` (EmbeddingGemma 2), `com.example.embeddinggemma-ane.plist` (EmbeddingGemma-300M) |
| `data/` | the public benchmark text both models are measured on, and its sources (`data/THIRD_PARTY.md`) |
| `requirements.txt` | Python dependencies for both models (EmbeddingGemma 2 adds `eg2/requirements.txt`) |
| `PORTING.md` | lessons for porting this approach to another NPU |
| `COREMLTOOLS-ISSUE.md` | the text of the `gelu` report (apple/coremltools#2930) |
| `LICENSE`, `NOTICE` | the licence, and the parts that come from elsewhere |

## Licence

The code is Apache-2.0 (`LICENSE`). `NOTICE` lists the parts that come from elsewhere: a modified coremltools function (BSD-3-Clause), and the excerpts in `data/corpus.json`, each under the licence of its source (`data/THIRD_PARTY.md`).

No weights are included, and the two models are licensed differently:
- **EmbeddingGemma 2:** Apache 2.0, and deployments must follow the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy) ([details](eg2/README.md#licence)).
- **EmbeddingGemma-300M:** the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and the Prohibited Use Policy. The Core ML models you build are derived from the weights, so if you share them, the Gemma terms apply ([details](docs/embeddinggemma-300m.md#licence)).
