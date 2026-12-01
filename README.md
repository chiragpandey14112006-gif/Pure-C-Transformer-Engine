# Pure-C-Transformer-Engine


# nanollm.c

[![Language](https://img.shields.io/badge/Language-C11-A8B9CC?style=flat-square&logo=c&logoColor=black)](#build--run)
[![Dependencies](https://img.shields.io/badge/Dependencies-Zero%20(libc%20%2B%20libm)-2ea44f?style=flat-square)](#)
[![Kernels](https://img.shields.io/badge/SIMD-AVX2%20%2B%20FMA%20%7C%20INT8-0f172a?style=flat-square)](#architecture)

A single-file, zero-dependency Transformer training and inference engine written in pure C.

`nanollm.c` implements an end-to-end Pre-Norm Llama-style language model from scratch in under 580 lines of C: Byte-Pair Encoding (BPE) training and tokenization, AVX2 + FMA linear algebra kernels, per-row INT8 quantized inference, autoregressive KV-cache decoding, full manual analytical backpropagation, AdamW optimization, and a built-in finite-difference gradient checker.

---

## Features

- **From-Scratch BPE Tokenizer**: Trains byte-level merge tables directly from raw text (`bpe_train`), starting from 256 byte tokens up to `BPE_MAX_VOCAB` (512) with lossless round-trip encoding and decoding.
- **Pre-Norm Llama-Style Transformer**: Combines RMSNorm, Rotary Positional Embeddings (RoPE), Multi-Head Causal Self-Attention, and SwiGLU feed-forward blocks inside a single contiguous parameter allocation (`ParamBuf`).
- **Hand-Tuned AVX2 + FMA Kernels**:
  - `matmul_fwd`: 4-row unrolled FP32 matrix-vector multiply using `_mm256_fmadd_ps` to hide FMA latency.
  - `matmul_bwd`: Vectorized fused gradient accumulation for both input gradients (`dx`) and weight gradients (`dw`).
  - `matmul_q8`: Per-row symmetric INT8 quantization (`[-127, 127]` with FP32 scales) paired with 32-element unrolled AVX2 integer dot products (`_mm256_cvtepi8_epi16` and `_mm256_madd_epi16`).
  - Automatic scalar fallback when compiling without AVX2/FMA or with `-DNANOLLM_FP64`.
- **Manual Analytical Backpropagation & AdamW**: Exact backward passes through cross-entropy loss, `lm_head`, RMSNorm, SwiGLU, attention softmax/QKV projections, inverse RoPE (`dir = -1`), and token embeddings, paired with bias-corrected AdamW (`beta1=0.9`, `beta2=0.999`, `wd=0.01`).
- **Autoregressive KV-Cache Inference**: Incremental token decoding (`forward_token_kv`) supporting both FP32 and INT8 quantized weights (`QuantWeights`).
- **Built-in Verification Suite (`--check`)**: Validates BPE round-trip fidelity, FP32 KV-cache parity against full-sequence forward, INT8 vs FP32 cosine similarity, and central finite-difference gradients across all 12 parameter groups.

---

## Architecture

```text
Raw Text ──► BPE Tokenizer (256 bytes -> up to 512 tokens)
                 │
                 ▼
          Token Embeddings (tok_emb)
                 │
                 ▼
    ┌──── Transformer Block (x n_layers) ────────────────────┐
    │  RMSNorm -> Q/K/V MatMul -> RoPE -> Causal MHA -> Wo   │
    │                                              + Residual│
    │  RMSNorm -> SwiGLU (SiLU(W1*x) * W3*x) -> W2           │
    │                                              + Residual│
    └────────────────────────────────────────────────────────┘
                 │
                 ▼
      Final RMSNorm -> LM Head -> Softmax / Cross-Entropy
                 │
        ┌────────┴────────┐
        ▼                 ▼
  Training Path     Inference Path
  Analytical Bwd    KV-Cache (FP32 or INT8 Q8Matrix)
  + AdamW Step      Greedy Autoregressive Decoding
```

### Core Components

| Module | Implementation Details |
| :--- | :--- |
| **Tokenizer** | `BpeTokenizer`: Greedy pair-frequency BPE over raw bytes (`BPE_MAX_VOCAB=512`, `BPE_MAX_TOKLEN=64`). |
| **Precision Control** | Defaults to `float` (`FP32`) with AVX2+FMA. Compile with `-DNANOLLM_FP64` to switch `real_t` to `double` for `1e-6` numerical gradient checks. |
| **Normalization & Position** | `rmsnorm_fwd` / `rmsnorm_bwd` (`eps = 1e-5`); `rope_apply` with base `10000.0`, sharing frequencies across heads. |
| **Quantization** | Dynamic activation quantization + pre-quantized row-wise INT8 weights (`Q8Matrix`) for `wq`, `wk`, `wv`, `wo`, `w1`, `w2`, `w3`, and `lm_head`. |
| **Memory Layout** | All trainable weights and gradients live in flat contiguous `ParamBuf` buffers (`12` parameter tensors). |

---

## Build & Run

Requires a C11 compiler (`clang` or `gcc`) and `libm` (`-lm`).

### 1. Release Build (AVX2 + FMA)

```bash
clang -O3 -mavx2 -mfma nanollm.c -lm -o nanollm
```

*(For CPUs without AVX2/FMA, omit `-mavx2 -mfma` to compile with the portable scalar kernels.)*

### 2. Strict Verification Build (FP64 + AddressSanitizer & UBSan)

```bash
clang -O1 -g -DNANOLLM_FP64 -fsanitize=address,undefined nanollm.c -lm -o nanollm_check
```

### 3. CLI Modes

| Command | Behavior |
| :--- | :--- |
| `./nanollm_check --check` | Runs BPE, KV-cache parity, INT8 similarity, and FP64 finite-difference gradient checks across all 12 weight groups. |
| `./nanollm --train` | Trains a 2-layer, 4-head (`dim=64`, `hidden_dim=128`, `seq_len=64`) model for 80 AdamW steps (`lr=3e-3`) on the built-in corpus and runs 24-token INT8 KV-cache generation. |
| `./nanollm --bench` | Benchmarks 400 iterations of `512x512` matrix-vector multiplication, reporting FP32 GFLOP/s vs INT8 GOPS. |
| `./nanollm` | Runs `--check`, `--train`, and `--bench` sequentially. |

Full verification pipeline:

```bash
./nanollm_check --check && ./nanollm --train && ./nanollm --bench
```

---

## Verification Guarantees (`--check`)

Running `--check` enforces four hard invariants and exits non-zero on failure:

1. **BPE Lossless Round-Trip**: Encoded byte stream must decode back byte-for-byte identically.
2. **KV-Cache Parity**: Autoregressive `forward_token_kv` logits must match full-sequence `forward_train` logits within `1e-5` max absolute error.
3. **INT8 Quantization Fidelity**: Quantized forward-pass logits must achieve `>= 0.99` cosine similarity against FP32 logits.
4. **Analytical Gradient Correctness**: Central finite-difference checks verify every parameter group (`tok_emb`, `rms_att`, `wq`, `wk`, `wv`, `wo`, `rms_ffn`, `w1`, `w2`, `w3`, `rms_final`, `lm_head`) within `1e-6` in FP64 (`5e-2` in FP32).

---

## Current Scope & Next Milestones

`nanollm.c` is built as a self-contained systems and deep-learning reference engine. Current limits include an embedded demo corpus, greedy decoding, single-threaded execution, and in-memory-only weights.

### Next Milestones
- [ ] CLI flags to ingest external `.txt` training corpora and serialize/load binary model checkpoints (`.bin`)
- [ ] Temperature, top-k, and top-p (nucleus) sampling for autoregressive generation
- [ ] OpenMP / pthreads parallelization across matrix rows and attention heads
- [ ] Grouped-Query Attention (GQA) and tiled FlashAttention-style memory reduction for longer context windows

---

## Author

Built by **Saksham Pandey** ([`@chiragpandey14112006-gif`](https://github.com/chiragpandey14112006-gif))
