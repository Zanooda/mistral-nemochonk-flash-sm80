# Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`) on 8× CMP 170HX (SM80)

High-speed serving setup for [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) (422.1B total / 24.1B active, 52 hybrid GDP + Sparse MQA blocks, 512 MXFP4 routed experts, 1M context, 3-token MTP, native Pixtral vision) on **8× fully unlocked NVIDIA CMP 170HX (SM80, 80 GB VRAM, full SM unlock, PCIe 4.0 x16, BAR1 P2P)**.

Built on the official prebuilt upstream vLLM nightly (`vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2`) + pure-Python Mistral 5 fork overlay (`mistral/Mistral5-NemoChonk-Preview@16916ca8`) + bind-mounted SM80/PP=2 Python overlays and a tiny standalone SM80 CUDA extension (`native/sm80_nemochonk_ops.so`, ~60s single-file `nvcc` build — zero vLLM C++/CUDA recompilation).

---

## Quick Start

1. **Download weights** (~258.3 GB / 13 shards) to `/models/NemoChonk-Flash-422B-A24B-Preview`:
   ```bash
   HF_HUB_ENABLE_HF_TRANSFER=1 hf download mistralai/NemoChonk-Flash-422B-A24B-Preview \
     --local-dir /models/NemoChonk-Flash-422B-A24B-Preview --max-workers 8
   ```
2. **Build & launch everything with one command** *(on first run, `./run.sh` automatically builds the thin `nemochonk-vllm:sm80` image in ~45s + compiles `native/sm80_nemochonk_ops.so` in ~60s — zero vLLM C++ rebuild — then launches `TP=4, PP=2`, `28,24` split, FlashInfer PCIe IPC AllReduce on dims `5632 & 1536`, 3-token MTP with local argmax, `per_row` top-k, fused SM80 GDP decode + chunked prefill, online Marlin W8A16 dense + `lm_head`, SM80 native FP32 router GEMV + Tensor-Core paged MQA logits, `MIXED_PREFILL=512` graphed up to `576` tokens with `INTERLEAVE=1`, Pixtral vision on port `8099`, `--served-model-name nemochonk-flash`)*:
   ```bash
   ./run.sh
   ```
   *(You can also run `./build-image.sh` or `./native/build_sm80_ops.sh` manually at any time.)*

Useful flags & env overrides:
- `./run.sh --tp8` — switch to `TP=8, PP=1`
- `./run.sh --no-mtp` / `./run.sh --mtp-tokens 2` — disable or tune MTP speculative tokens
- `./run.sh --model /path/to/weights` — custom checkpoint directory
- `NEMOCHONK_ONLINE_W8A16=0 ./run.sh` — 100% strictly lossless BF16 on dense projections & `lm_head` (keeps all 4 strictly lossless kernel wins active)
- `NEMOCHONK_ONLINE_W8A16_LM_HEAD=0 ./run.sh` — keep `lm_head` in BF16 while keeping W8A16 on `wqkv_gate` / dense MLPs
- `VLLM_NEMOCHONK_MIXED_DECODE_INTERLEAVE=0 ./run.sh` — disable decode interleaving (default `1` pure-decode FULL-graph step per 512-tok graphed prefill chunk; set `2` for lowest ITL or `0` for max mixed prefill drain)
- `NEMOCHONK_PREFILL_FASTLANE_TOKENS=0 ./run.sh` — disable short/prefix-cached prefill fast-lane (default `2048` uncached tokens; prevents a giant cold prefill from head-of-line blocking short or cached follow-up sessions)
- `NEMOCHONK_MAX_CONCURRENT_PREFILLS=1 ./run.sh` — disable fair concurrent prefill sharing (default `4` concurrent large prefills)
- `NEMOCHONK_FUSED_GDP_PREFILL_SM80=0 ./run.sh` — fall back to FLA's 3×-expanded chunked GDP prefill (default `1` runs our zero-spill native `R=3` SM80 Triton prefill kernel)
- `NEMOCHONK_MAX_PREFILL_CG_TOKENS=576` — Piecewise/Breakable prefill CUDA-graph capture ceiling (default `576` so 512-tok mixed chunks stay inside CUDA graphs)
- `NEMOCHONK_DRY_RUN=1 ./run.sh` — print the `docker run` command without starting

Recommended sampling (per Mistral's model card):
`temperature=1.0`, `top_p=1.0`, `min_p=0.005`, `reasoning_effort="low"|"high"|"max"`.

---

## Measured Performance (8× Unlocked CMP 170HX, PCIe 4.0 x16)

Default config (`TP=4, PP=2`, `VLLM_PP_LAYER_PARTITION=28,24`, `MTP_TOKENS=3`, `BATCH_TOKENS=4096`, `MIXED_PREFILL_TOKENS=512`, `NEMOCHONK_MAX_PREFILL_CG_TOKENS=576`, `VLLM_NEMOCHONK_MIXED_DECODE_INTERLEAVE=1`, `NEMOCHONK_FUSED_GDP_PREFILL_SM80=1`, `VLLM_USE_BREAKABLE_CUDAGRAPH=1`, BF16 KV cache = **4.90M tokens / 4.67× at 1M ctx**, 0% prefix-cache hit on prefill):

| Workload | Prefill (agg) | Baseline Decode | **Optimized Decode (per-req)** | **Optimized Decode (agg sum / wall)** | Gain vs Baseline |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Short ctx (~90 tok), C=1** | — | 119.0 tok/s | **152.4–159.7 tok/s** | **152.4–159.7 tok/s** | **+28–34%** |
| **Short ctx (~90 tok), C=4** | — | 86.2 / 344.7 | **123.2 tok/s** | **492.8 / 402.1 tok/s** | **+42.9%** |
| **Short ctx (~90 tok), C=16** | — | 66.0 / 1,056.7 | **95.6 tok/s** | **1,529.8 / 676.4 tok/s** | **+44.9%** |
| **65k ctx (65,536 tok), C=1** | **6,602 tok/s** (`9.92s`) | 122.0 tok/s | **146.4–152.2 tok/s** | **146.4–152.2 tok/s** | **+20–25%** |
| **65k ctx (65,536 tok), C=4** | **6,430 tok/s** (`40.7s` / 262k) | 74.6 / 298.3 | **115.5 tok/s** | **461.9 / 393.5 tok/s** | **+54.8%** |
| **65k ctx (65,536 tok), C=16** | **6,360 tok/s** (`164.8s` / 1.05M) | 50.9 / 814.7 | **75.4 tok/s** | **1,206.5 / 625.9 tok/s** | **+48.1%** |
| **Mixed (4 dec + cold 89.5k prefill)** | **2,961 tok/s** bg prefill | ~6 tok/s (`1.78s` ITL) | **20.2 tok/s** (`124 ms` ITL) | **80.8 tok/s** live decode | **+237% decode / +62% bg prefill** |

*(Short `C=1` / 65k `C=1` ranges show `K=3` vs `K=2` across MTP acceptance variance; `K=3` wins across all multi-stream and 65k prefill/decode workloads. Decode `agg sum` = sum of per-request decode rates while concurrent; `agg wall` = total output tokens divided by the entire first-TTFT-to-last-token wall window.)*

---

## SM80 & PP=2 Overlays and Custom Kernels

| Patch / File | What it does | Lossless? |
| :--- | :--- | :--- |
| `0001-sm80-humming-mxfp4-moe.patch` | Enables Humming SM80 W4A16 MXFP4 MoE (`CLAMPED_RELU2_NO_MUL`, NVRTC JIT) and downgrades FP8/MXFP8 activation keys to BF16 on pre-SM89. | Native MXFP4 |
| `0002-sm80-bf16-sparse-mqa.patch` | Unlocks `MistralSparseMQABackend` on SM80 with BF16 KV cache (**4.90M tokens / 4.67× at 1M ctx**). | Yes |
| `0003-sm80-triton-dsa-indexer.patch` | Software RNE E4M3FN encoding (`fp8_sm80.py`) + A100-tuned Triton DSA indexer (`mqa_logits_triton.py`, sub-tiled for hybrid `block_size=320`) + `sparse_indexer_topk_backend=per_row` (`2.7×` faster top-k: `179 µs → 66 µs`). | Yes (`100%` exact top-2048) |
| `0004-pp-mtp-embed-tokens.patch` | Under `PP=2`, loads `tok_embeddings.weight` on PP1 for MTP + implements `MistralLarge5MTP.get_top_tokens` for `use_local_argmax_reduction=True` (eliminates full 262k-vocab FP32 `AllGather` on every MTP draft step). | Yes (exact argmax identity) |
| `0005-scheduler-pp-spread-decode.patch` | Adaptive fair-LRU PP=2 decode spreading, always-on `decodes-first` FCFS, multimodal-aware `MIXED_PREFILL_TOKENS=512` cap (graphed up to `576` tokens), `VLLM_NEMOCHONK_MIXED_DECODE_INTERLEAVE=1`, short/prefix-cached prefill fast-lane (`PREFILL_FASTLANE_TOKENS=2048`, 4-step anti-starvation cap), and block-aligned fair concurrent prefill sharing (`MAX_CONCURRENT_PREFILLS=4`) so one giant cold prefill never head-of-line blocks other sessions. | Yes |
| `0006-pcie-p2p-custom-allreduce.patch` | Optional BAR1 P2P `CustomAllreduce` fallback (`NEMOCHONK_FLASHINFER_PCIE_IPC=0`). | Yes |
| `0007-sm80-online-w8a16-marlin-dense.patch` | Online Marlin INT8 (`gs=128`, `cos=0.999974`) for large BF16 dense projections (`wqkv_gate`, dense MLP, `shared_w1`, dual-path: Marlin W8A16 for decode/mixed `M<=512/128`, BF16 cuBLAS for `M=4096` prefill) + `ParallelLMHead` (`2.05–2.53×` faster, frees 346 MiB/GPU on PP1). Toggle off with `NEMOCHONK_ONLINE_W8A16=0`. | Near-lossless INT8 `gs=128` |
| `0008-sm80-fused-gdp-decode.patch` + `gdp_prefill_sm80.py` | Fused SM80 Triton Gated DeltaProduct (`R=3`) decode (`8.8×` eager / `13×` graphed: `180 µs → 13.5 µs`) **and** zero-spill native non-expanded `R=3` chunked prefill (`BT_TOK=21`, dyadic `64×64` BF16 TC inverse, parallel super-chunk affine scan for low-batch long prefills, token-only `O`: **`5.3×` faster at `T=512`** (`982 → 185 µs/layer`) and **`2.18–2.70×` faster at `T=4096`**). | Yes (`cos=0.99999+`, BF16 lossless) |
| `0009-flashinfer-pcie-ipc-latent-dim.patch` | Extends `FlashInferPcieIpcAllReduce` to also tune and serve `moe_latent_size=1536` alongside `hidden_size=5632` (covering all 38 Latent MoE AllReduces). | Yes |
| `0011-sm80-native-cuda-ops.patch` + `native/sm80_nemochonk_ops.cu` | Standalone `nvcc -arch=sm_80` CUDA ops: exact FP32 MoE router GEMV (`1.4–2.8×` faster than cuBLAS `ampere_sgemm` across `M=1..16`) + bank-conflict-free Tensor-Core (`mma.sync.m16n8k16`) fused-`next_n` paged MQA logits (`3.33×` faster at `B=1`, `166 µs → 50 µs`). | Yes (exact FP32 / `1e-7` rel) |
