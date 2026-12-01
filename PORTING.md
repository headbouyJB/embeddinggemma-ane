# Porting this approach to another NPU or embedding model

This repo runs EmbeddingGemma-300M and EmbeddingGemma 2 on the Apple Neural Engine; the lessons here come mostly from the EmbeddingGemma-300M build ([EmbeddingGemma 2](eg2/README.md) has its own findings). This page is for anyone, or their AI assistant, who wants faster, quieter local embeddings on a different NPU:
- an Intel Core Ultra NPU via OpenVINO;
- a Qualcomm Snapdragon X Hexagon NPU via ONNX Runtime's QNN execution provider;
- an AMD Ryzen AI (XDNA) NPU via the Ryzen AI Software and the Vitis AI execution provider;

and possibly with a different model, such as bge, nomic-embed, gte or Qwen3-Embedding.

Most of what we learned is about fp16 numerics, fixed shapes and checking where ops really run. That part transfers. The Core ML tooling does not. Claims about our own results link to sections of the [EmbeddingGemma-300M page](docs/embeddinggemma-300m.md). Vendor details link to the vendors' docs as of 2026-11; APIs change between releases, so where this page says **check**, confirm against the docs for your SDK version.

## 1. Start here

Before converting anything:

1. **Check what your indexing tool actually sends.** An NPU helps most when the tool re-embeds only the chunks that changed and sends them in batches. If it re-embeds everything on every run, fix that first: it saves more time than any accelerator.
2. **Measure your current baseline** on your own chunks, with the path you use today (llama.cpp, Ollama, sentence-transformers, a cloud API):
   - throughput in real tokens per second, over a fixed chunk set;
   - query latency for one short query, median and p90;
   - CPU and GPU use while it runs, and peak RSS;
   - power, if you can read it (on Linux, RAPL or a wall meter; on Windows, the vendor tools). We could not measure power ourselves ([Limits](docs/embeddinggemma-300m.md#limits)).
3. **Pick a fidelity reference:** the model in fp32 under sentence-transformers (or the model card's reference code) on the CPU. Save its vectors once and compare every later path against them.
4. **Switching models means re-embedding everything.** Vectors from different models are not comparable. Even the same model on two engines gives different vectors: ours against llama.cpp Q8_0 were cosine 0.99947 min, and we still recommend a full re-embed rather than mixing ([Limits](docs/embeddinggemma-300m.md#limits)). Prompt prefixes matter too: vectors made with and without a model's query/document prompts are different spaces ([Server](docs/embeddinggemma-300m.md#server)).

## 2. What transfers

### fp16 hazards

NPUs usually compute in fp16, bf16 or int8. On Intel's NPU, OpenVINO states the hardware computation precision is FP16 ([OpenVINO NPU device][ov-npu]). A model that is fine in fp32 or bf16 can break in fp16 in four ways we hit.

- **Residual-stream overflow.** In EmbeddingGemma, unscaled residual activations reached about 155k, past fp16's maximum of 65,504. A third-party ANE package without scaling gives NaN on CPU and GPU fp16 for this reason ([What loses precision](docs/embeddinggemma-300m.md#what-loses-precision-on-the-ane-and-the-fixes)).
  - **Fix:** if every reader of the residual stream is a norm (true of pre-norm transformers with RMSNorm), scale the embeddings and the norm gains that write into the stream by a power of two (we used α = 1/16), and scale those norms' eps by α². This is exact in real arithmetic.
  - **Check for your model:** run the fp32 model on your longest real chunks with forward hooks and log max |activation| per layer. Anything above roughly 30k is a risk. BERT-style post-norm models (bge, gte, nomic) and Qwen3 have different structures; the exact fold differs, so derive it for your graph.
- **Underflow in late-layer MLP products.** In our layers 19–22, `gelu(gate) * up` peaked near 0.5, so the `down_proj` products fell into fp16 subnormals. The ANE appears to flush those to zero; CPU and GPU fp16 did not ([What loses precision](docs/embeddinggemma-300m.md#what-loses-precision-on-the-ane-and-the-fixes)).
  - **Fix:** fold a per-layer power-of-two scale β into `up_proj` and scale the following norm's eps by β². Calibrate β on texts outside your fidelity set. A power of two keeps the fold exact.
  - **How we found it:** run only the first N layers on the device against the same truncated graph in fp32. Our error started in layers 18–23. Your NPU may or may not flush subnormals; **check** with a small test like the one below.
- **Vendor-lossy activation ops.** The ANE's native `gelu` op was less accurate than the same function written out with elementary ops ([What loses precision](docs/embeddinggemma-300m.md#what-loses-precision-on-the-ane-and-the-fixes)). Any NPU's fused GELU, SiLU, softmax, LayerNorm or RMSNorm kernel may use a lookup table or a coarser approximation.
  - **Test each op in isolation**, as [`repro/gelu_ane_repro.py`](repro/gelu_ane_repro.py) does: build a tiny fp16 graph of just that op on evenly spaced inputs, run it on the NPU and on the CPU, and compare both with a float64 reference. Make sure the tiny graph really lands on the NPU: one-op graphs are often placed on the CPU, so the repro wraps the op between two identity linears.
- **Compiler passes that re-fuse a decomposed op.** We wrote GELU-tanh out with `pow(x, 3)`. A coremltools pass recognised the pattern and put the native `gelu` op back. Writing x³ as `x*x*x` avoided it ([What loses precision](docs/embeddinggemma-300m.md#what-loses-precision-on-the-ane-and-the-fixes)). Every NPU compiler has pattern-matching fusion passes. After a rewrite, inspect the compiled graph, or the vendor's op report, to confirm your version survived.

In our case all three fixes together took the ANE from cosine 0.979 to 0.99998 (chunks min) against the fp32 graph, and both the β fold and explicit GELU were needed (the table in [What loses precision](docs/embeddinggemma-300m.md#what-loses-precision-on-the-ane-and-the-fixes)). Your model will have its own set: measure, don't copy the numbers.

### Static shapes and buckets

- **Build fixed-length "buckets"** (for example 64, 384, 512, …, your maximum), pad each input to the smallest bucket that fits, and pass an attention mask so padding does not change the result. Mean pooling must also be masked.
- **Dynamic shapes can silently fall back to the CPU.** Ours did: with `EnumeratedShapes` every op ran on the CPU at 797 tok/s; with `RangeDim` the compute plan claimed the ANE but the speed equalled `CPU_ONLY` (9,234 vs 9,246 tok/s) ([Limits](docs/embeddinggemma-300m.md#limits)). Trust timing, not only the plan.
- **Padding is the cost.** With 10 buckets it was +10–11% on our chunks; with 5 buckets, +21–22% ([Limits](docs/embeddinggemma-300m.md#limits)). Choose bucket edges from your real chunk-length histogram.
- More buckets cost nothing at run time for us, but each one is compiled separately on first load (about 2 minutes for 10; [Limits](docs/embeddinggemma-300m.md#limits)).

### Check placement

- Confirm where every op actually runs. On our build, 2,256 ops ran on the ANE and 6 on the CPU (the embedding gather and integer mask ops) ([What loses precision](docs/embeddinggemma-300m.md#what-loses-precision-on-the-ane-and-the-fixes)). A few CPU ops at the edges are fine; a CPU island in the middle of every layer is not.
- **Don't trust "ALL" or "AUTO" device settings.** Core ML's `ALL` ran our model on the GPU, at 7 ms a query and up to 14.8 GB RSS, instead of 2.37 ms on the ANE ([Results](docs/embeddinggemma-300m.md#results)). Name the NPU explicitly, and disable CPU fallback while testing so that a missing op fails loudly.
- Watch the GPU and CPU while the NPU runs: GPU use stayed at most 1% on the M4 Pro, and at its idle baseline on the mini, which confirmed placement independently ([Results](docs/embeddinggemma-300m.md#results)).

### Fidelity gate

- Compare every path to the fp32 reference by cosine, per text. Report **min and mean**, separately for documents and queries, and separately for **chunks longer than 512 tokens**: long inputs are where window and mask bugs show.
- Our results, for scale: chunks min 0.99987 (including the 29 chunks over 512 tokens), queries min 0.99999. llama.cpp Q8_0 on the same texts was 0.99961 / 0.99990 ([Results](docs/embeddinggemma-300m.md#results)).
- Set your bar before you start, for example "no worse than the path I use today". Compare like with like: the same tokenizer, the same prompts and the same truncation length.

### Long inputs and sliding-window attention

Some embedding models use sliding-window attention on some layers. EmbeddingGemma's sliding layers attend only to keys within a fixed distance of each query, bidirectionally. A bug class to look for in any port, library or conversion script:

- when a padding mask is passed, the code builds one padding-only mask and gives it to every layer, so the sliding window is silently dropped;
- results are correct for inputs shorter than the window and drift once inputs are longer;
- so a fidelity check on short texts passes, and a check on 1,000-token chunks fails.

**Probe:** embed one long text truncated to N tokens for a range of N (say 64 up to the maximum), compare each with the fp32 reference, and look for a cliff at the window size. Do this with a padding mask present, since that is the path that breaks.

### Benchmarking

- Use the **same chunk sets** for every path, and count **real tokens** only, so padding shows up as a cost inside the number ([Results](docs/embeddinggemma-300m.md#results)).
- Measure **query latency separately** from bulk throughput: they reward different things.
- Separate **cold load** (first compile) from **warm load**. Ours: about 2 minutes for 10 buckets on first load, 0.47 s cached on the mini (30.6 s on the M4 Pro, where three buckets recompiled). Our system cache held a limited number of programs, and a multifunction package was never cached ([Limits](docs/embeddinggemma-300m.md#limits)). Test what your NPU's cache does after a reboot and after a driver update.
- Say whether tokenisation and HTTP are included. Ours added about 1.2% and about 0.5 ms per query respectively ([Limits](docs/embeddinggemma-300m.md#limits), [Server results](docs/embeddinggemma-300m.md#server-results)).
- Repeat runs. Our first bulk pass after a server start was sometimes 7–20% slower, more often under a lowered process priority ([Server results](docs/embeddinggemma-300m.md#server-results)).

### Quantisation

8-bit weights halved our model's size but dropped chunks min to 0.9987, below llama.cpp Q8_0's 0.9996, so we kept fp16 ([Limits](docs/embeddinggemma-300m.md#limits)). Some NPUs need int8 or bf16 (see below). Measure each scheme with the fidelity gate; don't assume 8-bit is "lossless" for embeddings.

## 3. What does not transfer

These are Apple-specific: coremltools and Core ML packages, `CPU_AND_NE` compute units, `.mlmodelc` compilation and its caching behaviour, multifunction packages, `MLComputePlan`, and the coremltools crash workaround in [Known issues](docs/embeddinggemma-300m.md#known-issues). Rough equivalents:

| concept here | Intel NPU, OpenVINO | Snapdragon X, ONNX Runtime QNN EP | Ryzen AI, Vitis AI EP |
|---|---|---|---|
| fixed-length buckets | `Model.reshape` / `ov::Model::reshape` to static shapes ([changing input shapes][ov-reshape]); NPU dynamic shapes are a preview: bounded only, from NPU40XX (Lunar Lake) with recent drivers, and so far limited to vision models ([NPU device][ov-npu]) | dynamic shapes are not supported; fix every dimension ([QNN EP][qnn]) | **check**: the deployment page does not cover dynamic shapes ([model compilation][ryz-run]); plan on static shapes |
| pick the NPU explicitly | device `"NPU"`, not `AUTO`; `HETERO` is only partly supported ([NPU device][ov-npu]) | `backend_type` `htp` (the NPU) ([QNN EP][qnn]) | the Vitis AI EP; supported subgraphs go to the NPU, the rest to the CPU ([model compilation][ryz-run]) |
| precision | F32 and F16 models, U8 quantised; hardware computes in FP16; `ov::hint::inference_precision` exists, but its NPU values are not documented there (**check**) ([NPU device][ov-npu]) | the HTP backend "only supports quantized models" (QNN operators typically support uint8 and uint16), but `enable_htp_fp16_precision` (default on) runs fp32 models in fp16 (**check** which applies to your chip and QAIRT version) ([QNN EP][qnn]) | BF16 on STX/KRK or newer (an optional `config_file` tunes compilation); INT8 via AMD Quark, which lists INT8 for CNNs and BF16 for transformer models ([model compilation][ryz-run], [Quark for Ryzen AI][quark]) |
| per-layer precision hints (keep a sensitive op in higher precision) | **check**: not described on the NPU page | **check**: mixed precision through which ops you quantise (QDQ) | **check**: Quark config options |
| compile cache (`.mlmodelc`) | `cache_dir` stores the compiled blob ([model caching][ov-cache]); `export_model` / `import_model` blobs are not guaranteed compatible across OpenVINO versions ([NPU device][ov-npu]) | EPContext model: `ep.context_enable`, `ep.context_file_path`, `ep.context_embed_mode` ([QNN EP][qnn]) | `cache_dir`, `cache_key`, `enable_cache_file_io_in_mem=0`; EP context cache via `ep.context_enable` ([model compilation][ryz-run]) |
| placement check (`MLComputePlan`) | `OPENVINO_HETERO_VISUALIZE` dumps per-op affinity when using `HETERO` ([heterogeneous execution][ov-hetero]); `ov::enable_profiling` is listed for NPU ([NPU device][ov-npu]); **check** per-layer counters on your version | `session.disable_cpu_ep_fallback=1` makes unsupported ops fail instead of running on CPU; `profiling_level` / `profiling_file_path` write a CSV ([QNN EP][qnn]) | set `XLNX_ONNX_EP_REPORT_FILE` (e.g. `vitisai_ep_report.json`) for a CPU vs NPU node report ([model compilation][ryz-run]) |

Whatever the vendor tool reports, confirm it with timing and with CPU/GPU use, as in [Check placement](#check-placement): our own plan was wrong once.

## 4. Checklist

- [ ] The indexing tool re-embeds only changed chunks, in batches.
- [ ] Baseline measured: tok/s, query p50/p90, CPU/GPU use, RSS, power if possible.
- [ ] fp32 reference vectors saved for a fixed set of documents (including some over 512 tokens) and queries.
- [ ] Activation ranges logged per layer on long real chunks; overflow and underflow risks noted.
- [ ] Graph rewritten with exact power-of-two folds where needed; fp32 rewrite matches the reference at cosine 1.000000.
- [ ] Each activation and norm op tested in isolation on the NPU against float64.
- [ ] Compiled graph inspected: no rewrite re-fused by the compiler.
- [ ] Static buckets with attention mask and masked pooling; bucket edges from the real length histogram.
- [ ] Placement confirmed per op, with CPU fallback disabled for the test, and checked by timing.
- [ ] Sliding-window probe across lengths, with a mask present (if the model uses sliding windows).
- [ ] Fidelity gate passed: min and mean, docs, long docs and queries.
- [ ] Speed: same chunk sets, query latency separate, cold vs warm load, compile cache after reboot.
- [ ] Any quantisation measured against the gate, not assumed.
- [ ] Full re-embed planned; prompts and truncation length match how the index is queried.

## 5. Suggested plan

1. **Baseline** your current path on your chunks (section 1).
2. **Reference:** save fp32 sentence-transformers vectors and token counts.
3. **Convert with static buckets:** export the model with fixed sequence lengths and a mask input. Start with one bucket (say 512) until steps 4 and 5 pass, then add the rest.
4. **Placement check:** vendor report, CPU fallback disabled, and timing against a CPU-only run of the same graph.
5. **Fidelity:** cosine vs fp32; if it falls short, log activation ranges, bisect by layer count, test ops in isolation, and apply exact folds.
6. **Speed and power:** the same sets as the baseline, warm and cold, and CPU/GPU use alongside.
7. **Serve:** keep the process resident (first load compiles), route each input to the smallest bucket, return an error or truncate above the largest bucket, and re-embed the index. [`server/ane_server.py`](server/ane_server.py) shows one way to do the router, queue and OpenAI-compatible endpoint; the device layer is what you replace.

[ov-npu]: https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html
[ov-reshape]: https://docs.openvino.ai/2026/openvino-workflow/running-inference/model-input-output/changing-input-shape.html
[ov-cache]: https://docs.openvino.ai/2026/openvino-workflow/running-inference/optimize-inference/optimizing-latency/model-caching-overview.html
[ov-hetero]: https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/hetero-execution.html
[qnn]: https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html
[ryz-run]: https://ryzenai.docs.amd.com/en/latest/modelrun.html
[quark]: https://quark.docs.amd.com/latest/supported_accelerators/ryzenai/index.html
