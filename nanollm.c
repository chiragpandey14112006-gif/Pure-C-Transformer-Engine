/*
 * nanollm.c — Zero-Dependency Transformer Training & Inference Engine in Pure C
 * =============================================================================
 * Features:
 *   * Byte-Pair Encoding (BPE) tokenizer trained directly from raw text
 *   * Pre-Norm Llama-style Transformer: RMSNorm, RoPE, Multi-Head Causal Attention, SwiGLU
 *   * AVX2 + FMA SIMD kernels for FP32 forward/backward + INT8 quantized matmul
 *   * Autoregressive KV-cache inference verified bit-close against full-sequence forward
 *   * Complete manual analytical backpropagation + AdamW optimizer
 *   * Built-in finite-difference numerical gradient checker (--check), trainer (--train), bench (--bench)
 *
 * Build & Verify:
 *   clang -O3 -mavx2 -mfma nanollm.c -lm -o nanollm
 *   clang -O1 -g -DNANOLLM_FP64 -fsanitize=address,undefined nanollm.c -lm -o nanollm_check
 *   ./nanollm_check --check && ./nanollm --train && ./nanollm --bench
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if !defined(NANOLLM_FP64) && defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define USE_AVX2 1
#else
#define USE_AVX2 0
#endif

#ifdef NANOLLM_FP64
typedef double real_t;
#else
typedef float real_t;
#endif

static double now_sec(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static uint32_t rand_u32(void) {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return (uint32_t)((rng_state * 0x2545F4914F6CDD1DULL) >> 32);
}
static real_t rand_norm(real_t std) {
    double u1 = (rand_u32() + 1.0) / 4294967297.0;
    double u2 = (rand_u32() + 1.0) / 4294967297.0;
    return (real_t)(std * sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 1. BYTE-PAIR ENCODING (BPE) TOKENIZER
 * ═══════════════════════════════════════════════════════════════════════════ */

#define BPE_MAX_VOCAB 512
#define BPE_MAX_TOKLEN 64

typedef struct {
    int left, right, merged;
} BpeMerge;

typedef struct {
    int vocab_size;
    int num_merges;
    uint8_t tok_bytes[BPE_MAX_VOCAB][BPE_MAX_TOKLEN];
    int tok_len[BPE_MAX_VOCAB];
    BpeMerge merges[BPE_MAX_VOCAB];
} BpeTokenizer;

static void bpe_train(BpeTokenizer *bpe, const uint8_t *text, int len, int target_vocab) {
    memset(bpe, 0, sizeof(*bpe));
    if (target_vocab > BPE_MAX_VOCAB) target_vocab = BPE_MAX_VOCAB;
    for (int i = 0; i < 256; i++) {
        bpe->tok_bytes[i][0] = (uint8_t)i;
        bpe->tok_len[i] = 1;
    }
    bpe->vocab_size = 256;

    int *ids = (int *)malloc((size_t)len * sizeof(int));
    for (int i = 0; i < len; i++) ids[i] = text[i];
    int n = len;

    int *pair_counts = (int *)calloc((size_t)BPE_MAX_VOCAB * BPE_MAX_VOCAB, sizeof(int));
    while (bpe->vocab_size < target_vocab && n >= 2) {
        memset(pair_counts, 0, (size_t)bpe->vocab_size * (size_t)bpe->vocab_size * sizeof(int));
        int best_cnt = 1, best_a = -1, best_b = -1;
        for (int i = 0; i < n - 1; i++) {
            int a = ids[i], b = ids[i + 1];
            int c = ++pair_counts[a * bpe->vocab_size + b];
            if (c > best_cnt) { best_cnt = c; best_a = a; best_b = b; }
        }
        if (best_a < 0) break;
        if (bpe->tok_len[best_a] + bpe->tok_len[best_b] >= BPE_MAX_TOKLEN) break;

        int nid = bpe->vocab_size++;
        memcpy(bpe->tok_bytes[nid], bpe->tok_bytes[best_a], (size_t)bpe->tok_len[best_a]);
        memcpy(bpe->tok_bytes[nid] + bpe->tok_len[best_a], bpe->tok_bytes[best_b], (size_t)bpe->tok_len[best_b]);
        bpe->tok_len[nid] = bpe->tok_len[best_a] + bpe->tok_len[best_b];
        bpe->merges[bpe->num_merges++] = (BpeMerge){best_a, best_b, nid};

        int w = 0;
        for (int i = 0; i < n; i++) {
            if (i + 1 < n && ids[i] == best_a && ids[i + 1] == best_b) {
                ids[w++] = nid;
                i++;
            } else {
                ids[w++] = ids[i];
            }
        }
        n = w;
    }
    free(pair_counts);
    free(ids);
}

static int bpe_encode(const BpeTokenizer *bpe, const uint8_t *text, int len, int *out_ids, int max_out) {
    int n = len < max_out ? len : max_out;
    for (int i = 0; i < n; i++) out_ids[i] = text[i];
    for (int m = 0; m < bpe->num_merges; m++) {
        BpeMerge mr = bpe->merges[m];
        int w = 0;
        for (int i = 0; i < n; i++) {
            if (i + 1 < n && out_ids[i] == mr.left && out_ids[i + 1] == mr.right) {
                out_ids[w++] = mr.merged;
                i++;
            } else {
                out_ids[w++] = out_ids[i];
            }
        }
        n = w;
    }
    return n;
}

static int bpe_decode(const BpeTokenizer *bpe, const int *ids, int n, uint8_t *out, int max_out) {
    int pos = 0;
    for (int i = 0; i < n; i++) {
        int id = ids[i];
        if (id < 0 || id >= bpe->vocab_size) continue;
        int tl = bpe->tok_len[id];
        if (pos + tl >= max_out) break;
        memcpy(out + pos, bpe->tok_bytes[id], (size_t)tl);
        pos += tl;
    }
    out[pos] = 0;
    return pos;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 2. SIMD AVX2 + INT8 QUANTIZED LINEAR ALGEBRA KERNELS
 * ═══════════════════════════════════════════════════════════════════════════ */

/* y[rows] = W[rows, cols] @ x[cols] — 4-row unrolled AVX2+FMA to hide FMA latency */
static void matmul_fwd(real_t *y, const real_t *x, const real_t *w, int rows, int cols) {
#if USE_AVX2
    int i = 0;
    for (; i + 3 < rows; i += 4) {
        const float *w0 = w + (size_t)i * cols;
        const float *w1 = w0 + cols, *w2 = w1 + cols, *w3 = w2 + cols;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 7 < cols; j += 8) {
            __m256 vx = _mm256_loadu_ps(x + j);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + j), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + j), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + j), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + j), vx, a3);
        }
        __m128 s0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
        __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
        __m128 s2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
        __m128 s3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));
        s0 = _mm_hadd_ps(s0, s1);
        s2 = _mm_hadd_ps(s2, s3);
        s0 = _mm_hadd_ps(s0, s2);
        float out4[4];
        _mm_storeu_ps(out4, s0);
        for (; j < cols; j++) {
            float xv = x[j];
            out4[0] += w0[j] * xv; out4[1] += w1[j] * xv;
            out4[2] += w2[j] * xv; out4[3] += w3[j] * xv;
        }
        y[i] = out4[0]; y[i+1] = out4[1]; y[i+2] = out4[2]; y[i+3] = out4[3];
    }
    for (; i < rows; i++) {
        const float *wr = w + (size_t)i * cols;
        __m256 acc = _mm256_setzero_ps();
        int j = 0;
        for (; j + 7 < cols; j += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(wr + j), _mm256_loadu_ps(x + j), acc);
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
        float sum = _mm_cvtss_f32(s);
        for (; j < cols; j++) sum += wr[j] * x[j];
        y[i] = sum;
    }
#else
    for (int i = 0; i < rows; i++) {
        const real_t *wr = w + (size_t)i * cols;
        real_t sum = 0;
        for (int j = 0; j < cols; j++) sum += wr[j] * x[j];
        y[i] = sum;
    }
#endif
}

/* dx[cols] += W[rows, cols]^T @ dy[rows]; dw[rows, cols] += dy[rows] * x[cols]^T */
static void matmul_bwd(real_t *dx, real_t *dw, const real_t *dy, const real_t *x, const real_t *w, int rows, int cols) {
#if USE_AVX2
    for (int i = 0; i < rows; i++) {
        float dyi = dy[i];
        const float *wr = w + (size_t)i * cols;
        float *dwr = dw + (size_t)i * cols;
        __m256 vdy = _mm256_set1_ps(dyi);
        int j = 0;
        for (; j + 7 < cols; j += 8) {
            __m256 vx = _mm256_loadu_ps(x + j);
            __m256 vdw = _mm256_loadu_ps(dwr + j);
            _mm256_storeu_ps(dwr + j, _mm256_fmadd_ps(vdy, vx, vdw));

            __m256 vw = _mm256_loadu_ps(wr + j);
            __m256 vdx = _mm256_loadu_ps(dx + j);
            _mm256_storeu_ps(dx + j, _mm256_fmadd_ps(vdy, vw, vdx));
        }
        for (; j < cols; j++) {
            dwr[j] += dyi * x[j];
            dx[j] += dyi * wr[j];
        }
    }
#else
    for (int i = 0; i < rows; i++) {
        real_t dyi = dy[i];
        const real_t *wr = w + (size_t)i * cols;
        real_t *dwr = dw + (size_t)i * cols;
        for (int j = 0; j < cols; j++) {
            dwr[j] += dyi * x[j];
            dx[j] += dyi * wr[j];
        }
    }
#endif
}

typedef struct {
    int rows, cols;
    int8_t *q;
    float *scales;
} Q8Matrix;

static void quantize_rows_q8(int8_t *q, float *scales, const real_t *src, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        const real_t *row = src + (size_t)r * cols;
        double mx = 0.0;
        for (int c = 0; c < cols; c++) {
            double a = fabs((double)row[c]);
            if (a > mx) mx = a;
        }
        float sc = (mx > 1e-12) ? (float)(mx / 127.0) : 1.0f;
        scales[r] = sc;
        float inv = 1.0f / sc;
        int8_t *dst = q + (size_t)r * cols;
        for (int c = 0; c < cols; c++) {
            long v = lrint((double)row[c] * (double)inv);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            dst[c] = (int8_t)v;
        }
    }
}

/* INT8 quantized matrix-vector multiply with 32-elem AVX2 integer dot product */
static void matmul_q8(real_t *y, const real_t *x, const Q8Matrix *qm, int8_t *qx_scratch) {
    int rows = qm->rows, cols = qm->cols;
    float x_scale = 1.0f;
    quantize_rows_q8(qx_scratch, &x_scale, x, 1, cols);

    for (int i = 0; i < rows; i++) {
        const int8_t *wr = qm->q + (size_t)i * cols;
        int32_t acc_i = 0;
        int j = 0;
#if USE_AVX2
        __m256i vsum0 = _mm256_setzero_si256(), vsum1 = _mm256_setzero_si256();
        for (; j + 31 < cols; j += 32) {
            __m256i w16a = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(wr + j)));
            __m256i x16a = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(qx_scratch + j)));
            vsum0 = _mm256_add_epi32(vsum0, _mm256_madd_epi16(w16a, x16a));
            __m256i w16b = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(wr + j + 16)));
            __m256i x16b = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(qx_scratch + j + 16)));
            vsum1 = _mm256_add_epi32(vsum1, _mm256_madd_epi16(w16b, x16b));
        }
        for (; j + 15 < cols; j += 16) {
            __m256i w16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(wr + j)));
            __m256i x16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(qx_scratch + j)));
            vsum0 = _mm256_add_epi32(vsum0, _mm256_madd_epi16(w16, x16));
        }
        __m256i vsum = _mm256_add_epi32(vsum0, vsum1);
        __m128i hi = _mm256_extracti128_si256(vsum, 1);
        __m128i lo = _mm256_castsi256_si128(vsum);
        __m128i s = _mm_add_epi32(lo, hi);
        s = _mm_hadd_epi32(s, s);
        s = _mm_hadd_epi32(s, s);
        acc_i = _mm_cvtsi128_si32(s);
#endif
        for (; j < cols; j++) acc_i += (int32_t)wr[j] * (int32_t)qx_scratch[j];
        y[i] = (real_t)((double)acc_i * (double)qm->scales[i] * (double)x_scale);
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 3. TRANSFORMER CONFIG, WEIGHTS, KV-CACHE & ACTIVATION BUFFERS
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    int vocab_size;
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int seq_len;
} Config;

typedef struct {
    real_t *tok_emb;    /* [vocab, dim] */
    real_t *rms_att;    /* [L, dim] */
    real_t *wq;         /* [L, dim, dim] */
    real_t *wk;         /* [L, dim, dim] */
    real_t *wv;         /* [L, dim, dim] */
    real_t *wo;         /* [L, dim, dim] */
    real_t *rms_ffn;    /* [L, dim] */
    real_t *w1;         /* [L, hidden, dim] */
    real_t *w2;         /* [L, dim, hidden] */
    real_t *w3;         /* [L, hidden, dim] */
    real_t *rms_final;  /* [dim] */
    real_t *lm_head;    /* [vocab, dim] */
    real_t *data;       /* Single contiguous allocation */
    size_t n_params;
} ParamBuf;

static void alloc_params(ParamBuf *p, const Config *c) {
    size_t V = (size_t)c->vocab_size, D = (size_t)c->dim, H = (size_t)c->hidden_dim, L = (size_t)c->n_layers;
    size_t n = V*D + L*D + 4*L*D*D + L*D + 2*L*H*D + L*D*H + D + V*D;
    p->n_params = n;
    p->data = (real_t *)calloc(n, sizeof(real_t));
    real_t *cur = p->data;
    p->tok_emb   = cur; cur += V*D;
    p->rms_att   = cur; cur += L*D;
    p->wq        = cur; cur += L*D*D;
    p->wk        = cur; cur += L*D*D;
    p->wv        = cur; cur += L*D*D;
    p->wo        = cur; cur += L*D*D;
    p->rms_ffn   = cur; cur += L*D;
    p->w1        = cur; cur += L*H*D;
    p->w2        = cur; cur += L*D*H;
    p->w3        = cur; cur += L*H*D;
    p->rms_final = cur; cur += D;
    p->lm_head   = cur;
}

static void init_weights(ParamBuf *w, const Config *c) {
    rng_state = 0x13579BDF2468ACE0ULL;
    size_t V = (size_t)c->vocab_size, D = (size_t)c->dim, H = (size_t)c->hidden_dim, L = (size_t)c->n_layers;
    real_t sd = (real_t)(0.18 / sqrt((double)D));
    for (size_t i = 0; i < V * D; i++) w->tok_emb[i] = rand_norm(sd);
    for (size_t i = 0; i < L * D; i++) { w->rms_att[i] = 1.0; w->rms_ffn[i] = 1.0; }
    for (size_t i = 0; i < D; i++) w->rms_final[i] = 1.0;
    for (size_t i = 0; i < L * D * D; i++) {
        w->wq[i] = rand_norm(sd); w->wk[i] = rand_norm(sd);
        w->wv[i] = rand_norm(sd); w->wo[i] = rand_norm(sd);
    }
    for (size_t i = 0; i < L * H * D; i++) {
        w->w1[i] = rand_norm(sd); w->w3[i] = rand_norm(sd);
    }
    for (size_t i = 0; i < L * D * H; i++) w->w2[i] = rand_norm((real_t)(0.18 / sqrt((double)H)));
    for (size_t i = 0; i < V * D; i++) w->lm_head[i] = rand_norm(sd);
}

/* RMSNorm forward & exact analytical backward */
static void rmsnorm_fwd(real_t *out, real_t *inv_rms_out, const real_t *x, const real_t *w, int d) {
    real_t ss = 0;
    for (int i = 0; i < d; i++) ss += x[i] * x[i];
    real_t inv = (real_t)(1.0 / sqrt((double)(ss / d) + 1e-5));
    if (inv_rms_out) *inv_rms_out = inv;
    for (int i = 0; i < d; i++) out[i] = w[i] * (x[i] * inv);
}

static void rmsnorm_bwd(real_t *dx, real_t *dw, const real_t *dy, const real_t *x, const real_t *w, real_t inv, int d) {
    real_t dot = 0;
    for (int i = 0; i < d; i++) {
        dw[i] += dy[i] * (x[i] * inv);
        dot += dy[i] * w[i] * x[i];
    }
    real_t scale = (dot * inv * inv * inv) / (real_t)d;
    for (int i = 0; i < d; i++) {
        dx[i] += dy[i] * w[i] * inv - x[i] * scale;
    }
}

/* Rotary Positional Embeddings (RoPE) — compute each freq once across all heads */
static void rope_apply(real_t *q, real_t *k, int pos, int dim, int n_heads, int dir) {
    int hd = dim / n_heads;
    double step = pow(10000.0, -2.0 / (double)hd);
    double freq = (double)pos;
    for (int i = 0; i < hd; i += 2) {
        real_t cs = (real_t)cos(freq), sn = (real_t)(dir * sin(freq));
        freq *= step;
        for (int h = 0; h < n_heads; h++) {
            real_t *qh = q + h * hd;
            real_t q0 = qh[i], q1 = qh[i + 1];
            qh[i]     = q0 * cs - q1 * sn;
            qh[i + 1] = q0 * sn + q1 * cs;
            if (k) {
                real_t *kh = k + h * hd;
                real_t k0 = kh[i], k1 = kh[i + 1];
                kh[i]     = k0 * cs - k1 * sn;
                kh[i + 1] = k0 * sn + k1 * cs;
            }
        }
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 4. FULL-SEQUENCE TRAINING FORWARD & BACKWARD PASSES
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    int T;
    real_t *x_in;          /* [L, T, D] */
    real_t *xb;            /* [L, T, D] */
    real_t *rms_att_inv;   /* [L, T] */
    real_t *q, *k, *v;     /* [L, T, D] */
    real_t *att_probs;     /* [L, n_heads, T, T] */
    real_t *att_out;       /* [L, T, D] */
    real_t *x_mid;         /* [L, T, D] */
    real_t *xfn;           /* [L, T, D] */
    real_t *rms_ffn_inv;   /* [L, T] */
    real_t *h1, *h3;       /* [L, T, H] */
    real_t *h_act;         /* [L, T, H] */
    real_t *x_out;         /* [T, D] */
    real_t *x_final;       /* [T, D] */
    real_t *rms_fin_inv;   /* [T] */
    real_t *logits;        /* [T, V] */
    real_t *probs;         /* [T, V] */
    /* Scratch backward buffers */
    real_t *dx, *dx_next, *dxb, *dq, *dk, *dv, *datt, *datt_p, *dh1, *dh3, *dhact, *dlogits;
} TrainCache;

static void alloc_cache(TrainCache *ac, const Config *c, int T) {
    memset(ac, 0, sizeof(*ac));
    ac->T = T;
    size_t L = (size_t)c->n_layers, D = (size_t)c->dim, H = (size_t)c->hidden_dim;
    size_t V = (size_t)c->vocab_size, nH = (size_t)c->n_heads, t = (size_t)T;
    ac->x_in        = (real_t *)calloc(L*t*D, sizeof(real_t));
    ac->xb          = (real_t *)calloc(L*t*D, sizeof(real_t));
    ac->rms_att_inv = (real_t *)calloc(L*t, sizeof(real_t));
    ac->q           = (real_t *)calloc(L*t*D, sizeof(real_t));
    ac->k           = (real_t *)calloc(L*t*D, sizeof(real_t));
    ac->v           = (real_t *)calloc(L*t*D, sizeof(real_t));
    ac->att_probs   = (real_t *)calloc(L*nH*t*t, sizeof(real_t));
    ac->att_out     = (real_t *)calloc(L*t*D, sizeof(real_t));
    ac->x_mid       = (real_t *)calloc(L*t*D, sizeof(real_t));
    ac->xfn         = (real_t *)calloc(L*t*D, sizeof(real_t));
    ac->rms_ffn_inv = (real_t *)calloc(L*t, sizeof(real_t));
    ac->h1          = (real_t *)calloc(L*t*H, sizeof(real_t));
    ac->h3          = (real_t *)calloc(L*t*H, sizeof(real_t));
    ac->h_act       = (real_t *)calloc(L*t*H, sizeof(real_t));
    ac->x_out       = (real_t *)calloc(t*D, sizeof(real_t));
    ac->x_final     = (real_t *)calloc(t*D, sizeof(real_t));
    ac->rms_fin_inv = (real_t *)calloc(t, sizeof(real_t));
    ac->logits      = (real_t *)calloc(t*V, sizeof(real_t));
    ac->probs       = (real_t *)calloc(t*V, sizeof(real_t));

    ac->dx      = (real_t *)calloc(t*D, sizeof(real_t));
    ac->dx_next = (real_t *)calloc(t*D, sizeof(real_t));
    ac->dxb     = (real_t *)calloc(t*D, sizeof(real_t));
    ac->dq      = (real_t *)calloc(t*D, sizeof(real_t));
    ac->dk      = (real_t *)calloc(t*D, sizeof(real_t));
    ac->dv      = (real_t *)calloc(t*D, sizeof(real_t));
    ac->datt    = (real_t *)calloc(t*D, sizeof(real_t));
    ac->datt_p  = (real_t *)calloc(nH*t*t, sizeof(real_t));
    ac->dh1     = (real_t *)calloc(t*H, sizeof(real_t));
    ac->dh3     = (real_t *)calloc(t*H, sizeof(real_t));
    ac->dhact   = (real_t *)calloc(t*H, sizeof(real_t));
    ac->dlogits = (real_t *)calloc(t*V, sizeof(real_t));
}

static void free_cache(TrainCache *ac) {
    free(ac->x_in); free(ac->xb); free(ac->rms_att_inv); free(ac->q); free(ac->k); free(ac->v);
    free(ac->att_probs); free(ac->att_out); free(ac->x_mid); free(ac->xfn); free(ac->rms_ffn_inv);
    free(ac->h1); free(ac->h3); free(ac->h_act); free(ac->x_out); free(ac->x_final);
    free(ac->rms_fin_inv); free(ac->logits); free(ac->probs);
    free(ac->dx); free(ac->dx_next); free(ac->dxb); free(ac->dq); free(ac->dk); free(ac->dv);
    free(ac->datt); free(ac->datt_p); free(ac->dh1); free(ac->dh3); free(ac->dhact); free(ac->dlogits);
}

static real_t forward_train(const Config *c, const ParamBuf *w, const int *tokens, const int *targets, int T, TrainCache *ac) {
    int D = c->dim, H = c->hidden_dim, L = c->n_layers, V = c->vocab_size, nH = c->n_heads, hd = D / nH;
    real_t *cur_x = ac->x_in;
    for (int t = 0; t < T; t++) memcpy(cur_x + t*D, w->tok_emb + tokens[t]*D, (size_t)D * sizeof(real_t));

    for (int l = 0; l < L; l++) {
        real_t *xin   = ac->x_in + l*T*D;
        real_t *xb    = ac->xb + l*T*D;
        real_t *rinvA = ac->rms_att_inv + l*T;
        real_t *ql    = ac->q + l*T*D, *kl = ac->k + l*T*D, *vl = ac->v + l*T*D;
        real_t *ap    = ac->att_probs + l*nH*T*T;
        real_t *aout  = ac->att_out + l*T*D;
        real_t *xmid  = ac->x_mid + l*T*D;
        real_t *xfn   = ac->xfn + l*T*D;
        real_t *rinvF = ac->rms_ffn_inv + l*T;
        real_t *h1    = ac->h1 + l*T*H, *h3 = ac->h3 + l*T*H, *hact = ac->h_act + l*T*H;
        real_t *xnext = (l + 1 < L) ? (ac->x_in + (l + 1)*T*D) : ac->x_out;

        for (int t = 0; t < T; t++) {
            rmsnorm_fwd(xb + t*D, &rinvA[t], xin + t*D, w->rms_att + l*D, D);
            matmul_fwd(ql + t*D, xb + t*D, w->wq + l*D*D, D, D);
            matmul_fwd(kl + t*D, xb + t*D, w->wk + l*D*D, D, D);
            matmul_fwd(vl + t*D, xb + t*D, w->wv + l*D*D, D, D);
            rope_apply(ql + t*D, kl + t*D, t, D, nH, 1);
        }

        /* Multi-head causal self-attention */
        real_t inv_sq = (real_t)(1.0 / sqrt((double)hd));
        for (int h = 0; h < nH; h++) {
            for (int t = 0; t < T; t++) {
                real_t *qh = ql + t*D + h*hd;
                real_t *pr = ap + ((h*T + t) * T);
                real_t mx = -1e30f;
                for (int s = 0; s <= t; s++) {
                    real_t *kh = kl + s*D + h*hd;
                    real_t sc = 0;
                    for (int i = 0; i < hd; i++) sc += qh[i] * kh[i];
                    sc *= inv_sq;
                    pr[s] = sc;
                    if (sc > mx) mx = sc;
                }
                real_t sum = 0;
                for (int s = 0; s <= t; s++) { pr[s] = (real_t)exp((double)(pr[s] - mx)); sum += pr[s]; }
                for (int s = 0; s <= t; s++) pr[s] /= sum;
                for (int s = t + 1; s < T; s++) pr[s] = 0;

                real_t *oh = aout + t*D + h*hd;
                for (int i = 0; i < hd; i++) {
                    real_t acc = 0;
                    for (int s = 0; s <= t; s++) acc += pr[s] * vl[s*D + h*hd + i];
                    oh[i] = acc;
                }
            }
        }

        for (int t = 0; t < T; t++) {
            matmul_fwd(xmid + t*D, aout + t*D, w->wo + l*D*D, D, D);
            for (int i = 0; i < D; i++) xmid[t*D + i] += xin[t*D + i];
            rmsnorm_fwd(xfn + t*D, &rinvF[t], xmid + t*D, w->rms_ffn + l*D, D);
            matmul_fwd(h1 + t*H, xfn + t*D, w->w1 + l*H*D, H, D);
            matmul_fwd(h3 + t*H, xfn + t*D, w->w3 + l*H*D, H, D);
            for (int i = 0; i < H; i++) {
                real_t z = h1[t*H + i];
                real_t sig = (real_t)(1.0 / (1.0 + exp(-(double)z)));
                hact[t*H + i] = (z * sig) * h3[t*H + i];
            }
            matmul_fwd(xnext + t*D, hact + t*H, w->w2 + l*D*H, D, H);
            for (int i = 0; i < D; i++) xnext[t*D + i] += xmid[t*D + i];
        }
    }

    real_t total_loss = 0;
    for (int t = 0; t < T; t++) {
        rmsnorm_fwd(ac->x_final + t*D, &ac->rms_fin_inv[t], ac->x_out + t*D, w->rms_final, D);
        real_t *lg = ac->logits + t*V, *pr = ac->probs + t*V;
        matmul_fwd(lg, ac->x_final + t*D, w->lm_head, V, D);
        real_t mx = -1e30f;
        for (int v = 0; v < V; v++) if (lg[v] > mx) mx = lg[v];
        real_t sum = 0;
        for (int v = 0; v < V; v++) { pr[v] = (real_t)exp((double)(lg[v] - mx)); sum += pr[v]; }
        for (int v = 0; v < V; v++) pr[v] /= sum;
        total_loss -= (real_t)log((double)(pr[targets[t]] + 1e-12));
    }
    return total_loss / (real_t)T;
}

static void backward_train(const Config *c, const ParamBuf *w, const int *tokens, const int *targets, int T, const TrainCache *ac, ParamBuf *g) {
    memset(g->data, 0, g->n_params * sizeof(real_t));
    int D = c->dim, H = c->hidden_dim, L = c->n_layers, V = c->vocab_size, nH = c->n_heads, hd = D / nH;

    memset(ac->dx_next, 0, (size_t)T * D * sizeof(real_t));
    for (int t = 0; t < T; t++) {
        real_t *dl = ac->dlogits + t*V;
        const real_t *pr = ac->probs + t*V;
        for (int v = 0; v < V; v++) dl[v] = (pr[v] - (v == targets[t] ? 1.0f : 0.0f)) / (real_t)T;
        real_t *dxf = ac->dxb + t*D;
        memset(dxf, 0, (size_t)D * sizeof(real_t));
        matmul_bwd(dxf, g->lm_head, dl, ac->x_final + t*D, w->lm_head, V, D);
        rmsnorm_bwd(ac->dx_next + t*D, g->rms_final, dxf, ac->x_out + t*D, w->rms_final, ac->rms_fin_inv[t], D);
    }

    for (int l = L - 1; l >= 0; l--) {
        const real_t *xin   = ac->x_in + l*T*D;
        const real_t *xb    = ac->xb + l*T*D;
        const real_t *rinvA = ac->rms_att_inv + l*T;
        const real_t *ql    = ac->q + l*T*D, *kl = ac->k + l*T*D, *vl = ac->v + l*T*D;
        const real_t *ap    = ac->att_probs + l*nH*T*T;
        const real_t *aout  = ac->att_out + l*T*D;
        const real_t *xmid  = ac->x_mid + l*T*D;
        const real_t *xfn   = ac->xfn + l*T*D;
        const real_t *rinvF = ac->rms_ffn_inv + l*T;
        const real_t *h1    = ac->h1 + l*T*H, *h3 = ac->h3 + l*T*H, *hact = ac->h_act + l*T*H;

        /* dx holds dL/d(xmid) starting from residual + FFN path */
        memcpy(ac->dx, ac->dx_next, (size_t)T * D * sizeof(real_t));
        memset(ac->dxb, 0, (size_t)T * D * sizeof(real_t));

        for (int t = 0; t < T; t++) {
            memset(ac->dhact + t*H, 0, (size_t)H * sizeof(real_t));
            matmul_bwd(ac->dhact + t*H, g->w2 + l*D*H, ac->dx_next + t*D, hact + t*H, w->w2 + l*D*H, D, H);
            for (int i = 0; i < H; i++) {
                real_t z = h1[t*H + i];
                real_t sig = (real_t)(1.0 / (1.0 + exp(-(double)z)));
                real_t silu = z * sig;
                real_t dsilu = sig * ((real_t)1.0 + z * ((real_t)1.0 - sig));
                real_t dha = ac->dhact[t*H + i];
                ac->dh3[t*H + i] = dha * silu;
                ac->dh1[t*H + i] = dha * h3[t*H + i] * dsilu;
            }
            matmul_bwd(ac->dxb + t*D, g->w1 + l*H*D, ac->dh1 + t*H, xfn + t*D, w->w1 + l*H*D, H, D);
            matmul_bwd(ac->dxb + t*D, g->w3 + l*H*D, ac->dh3 + t*H, xfn + t*D, w->w3 + l*H*D, H, D);
            rmsnorm_bwd(ac->dx + t*D, g->rms_ffn + l*D, ac->dxb + t*D, xmid + t*D, w->rms_ffn + l*D, rinvF[t], D);
        }

        /* Attention backward */
        memset(ac->datt, 0, (size_t)T * D * sizeof(real_t));
        for (int t = 0; t < T; t++) {
            matmul_bwd(ac->datt + t*D, g->wo + l*D*D, ac->dx + t*D, aout + t*D, w->wo + l*D*D, D, D);
        }

        memset(ac->dq, 0, (size_t)T * D * sizeof(real_t));
        memset(ac->dk, 0, (size_t)T * D * sizeof(real_t));
        memset(ac->dv, 0, (size_t)T * D * sizeof(real_t));
        real_t inv_sq = (real_t)(1.0 / sqrt((double)hd));

        for (int h = 0; h < nH; h++) {
            for (int t = 0; t < T; t++) {
                const real_t *pr = ap + ((h*T + t) * T);
                const real_t *doh = ac->datt + t*D + h*hd;
                real_t *dp = ac->datt_p + ((h*T + t) * T);
                real_t dot_p = 0;
                for (int s = 0; s <= t; s++) {
                    real_t acc = 0;
                    const real_t *vh = vl + s*D + h*hd;
                    for (int i = 0; i < hd; i++) {
                        acc += doh[i] * vh[i];
                        ac->dv[s*D + h*hd + i] += pr[s] * doh[i];
                    }
                    dp[s] = acc;
                    dot_p += pr[s] * acc;
                }
                real_t *dqh = ac->dq + t*D + h*hd;
                const real_t *qh = ql + t*D + h*hd;
                for (int s = 0; s <= t; s++) {
                    real_t dscore = pr[s] * (dp[s] - dot_p) * inv_sq;
                    const real_t *kh = kl + s*D + h*hd;
                    real_t *dkh = ac->dk + s*D + h*hd;
                    for (int i = 0; i < hd; i++) {
                        dqh[i] += dscore * kh[i];
                        dkh[i] += dscore * qh[i];
                    }
                }
            }
        }

        memset(ac->dxb, 0, (size_t)T * D * sizeof(real_t));
        memcpy(ac->dx_next, ac->dx, (size_t)T * D * sizeof(real_t));
        for (int t = 0; t < T; t++) {
            rope_apply(ac->dq + t*D, ac->dk + t*D, t, D, nH, -1);
            matmul_bwd(ac->dxb + t*D, g->wq + l*D*D, ac->dq + t*D, xb + t*D, w->wq + l*D*D, D, D);
            matmul_bwd(ac->dxb + t*D, g->wk + l*D*D, ac->dk + t*D, xb + t*D, w->wk + l*D*D, D, D);
            matmul_bwd(ac->dxb + t*D, g->wv + l*D*D, ac->dv + t*D, xb + t*D, w->wv + l*D*D, D, D);
            rmsnorm_bwd(ac->dx_next + t*D, g->rms_att + l*D, ac->dxb + t*D, xin + t*D, w->rms_att + l*D, rinvA[t], D);
        }
    }

    for (int t = 0; t < T; t++) {
        real_t *de = g->tok_emb + tokens[t]*D;
        for (int i = 0; i < D; i++) de[i] += ac->dx_next[t*D + i];
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 5. AUTOREGRESSIVE KV-CACHE INFERENCE (FP32 & INT8 QUANTIZED)
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    Q8Matrix wq, wk, wv, wo, w1, w2, w3, lm_head;
} QuantWeights;

typedef struct {
    real_t *k_cache; /* [L, seq_len, D] */
    real_t *v_cache; /* [L, seq_len, D] */
    real_t *x, *xb, *q, *att, *h1, *h3, *hact, *logits;
    int8_t *qx_scratch;
} KVCacheState;

static void alloc_kv_state(KVCacheState *st, const Config *c) {
    size_t L = (size_t)c->n_layers, S = (size_t)c->seq_len, D = (size_t)c->dim, H = (size_t)c->hidden_dim, V = (size_t)c->vocab_size;
    st->k_cache = (real_t *)calloc(L*S*D, sizeof(real_t));
    st->v_cache = (real_t *)calloc(L*S*D, sizeof(real_t));
    st->x = (real_t *)calloc(D, sizeof(real_t));
    st->xb = (real_t *)calloc(D, sizeof(real_t));
    st->q = (real_t *)calloc(D, sizeof(real_t));
    st->att = (real_t *)calloc(D, sizeof(real_t));
    st->h1 = (real_t *)calloc(H, sizeof(real_t));
    st->h3 = (real_t *)calloc(H, sizeof(real_t));
    st->hact = (real_t *)calloc(H, sizeof(real_t));
    st->logits = (real_t *)calloc(V, sizeof(real_t));
    st->qx_scratch = (int8_t *)calloc((size_t)(D > H ? D : H), sizeof(int8_t));
}

static void free_kv_state(KVCacheState *st) {
    free(st->k_cache); free(st->v_cache); free(st->x); free(st->xb); free(st->q);
    free(st->att); free(st->h1); free(st->h3); free(st->hact); free(st->logits); free(st->qx_scratch);
}

static void alloc_q8(Q8Matrix *m, const real_t *src, int r, int col) {
    m->rows = r; m->cols = col;
    m->q = (int8_t *)malloc((size_t)r * col);
    m->scales = (float *)malloc((size_t)r * sizeof(float));
    quantize_rows_q8(m->q, m->scales, src, r, col);
}

static void free_q8(Q8Matrix *m) { free(m->q); free(m->scales); }

static void build_quant_weights(QuantWeights *qw, const Config *c, const ParamBuf *w) {
    int L = c->n_layers, D = c->dim, H = c->hidden_dim, V = c->vocab_size;
    alloc_q8(&qw->wq, w->wq, L*D, D); alloc_q8(&qw->wk, w->wk, L*D, D);
    alloc_q8(&qw->wv, w->wv, L*D, D); alloc_q8(&qw->wo, w->wo, L*D, D);
    alloc_q8(&qw->w1, w->w1, L*H, D); alloc_q8(&qw->w2, w->w2, L*D, H);
    alloc_q8(&qw->w3, w->w3, L*H, D); alloc_q8(&qw->lm_head, w->lm_head, V, D);
}

static void free_quant_weights(QuantWeights *qw) {
    free_q8(&qw->wq); free_q8(&qw->wk); free_q8(&qw->wv); free_q8(&qw->wo);
    free_q8(&qw->w1); free_q8(&qw->w2); free_q8(&qw->w3); free_q8(&qw->lm_head);
}

static void q8_submat(const Q8Matrix *full, int layer, int rows_per_layer, Q8Matrix *sub) {
    sub->rows = rows_per_layer;
    sub->cols = full->cols;
    sub->q = full->q + (size_t)layer * rows_per_layer * full->cols;
    sub->scales = full->scales + (size_t)layer * rows_per_layer;
}

static void proj_kv_layer(real_t *y, const real_t *x, const real_t *wf, const Q8Matrix *qm, int layer, int rows, int cols, int8_t *qx, int use_int8) {
    if (use_int8 && qm) {
        Q8Matrix sub;
        q8_submat(qm, layer, rows, &sub);
        matmul_q8(y, x, &sub, qx);
    } else {
        matmul_fwd(y, x, wf + (size_t)layer * rows * cols, rows, cols);
    }
}

static real_t *forward_token_kv(const Config *c, const ParamBuf *w, const QuantWeights *qw, KVCacheState *st, int token, int pos, int use_int8) {
    int D = c->dim, H = c->hidden_dim, L = c->n_layers, V = c->vocab_size, nH = c->n_heads, hd = D / nH, S = c->seq_len;
    if (pos < 0 || pos >= S) return st->logits;
    memcpy(st->x, w->tok_emb + token * D, (size_t)D * sizeof(real_t));
    real_t *scores = (real_t *)malloc((size_t)(pos + 1) * sizeof(real_t));
    real_t inv_sq = (real_t)(1.0 / sqrt((double)hd));

    for (int l = 0; l < L; l++) {
        rmsnorm_fwd(st->xb, NULL, st->x, w->rms_att + l*D, D);
        real_t *kc = st->k_cache + l*S*D + pos*D;
        real_t *vc = st->v_cache + l*S*D + pos*D;
        proj_kv_layer(st->q, st->xb, w->wq, qw ? &qw->wq : NULL, l, D, D, st->qx_scratch, use_int8);
        proj_kv_layer(kc,    st->xb, w->wk, qw ? &qw->wk : NULL, l, D, D, st->qx_scratch, use_int8);
        proj_kv_layer(vc,    st->xb, w->wv, qw ? &qw->wv : NULL, l, D, D, st->qx_scratch, use_int8);
        rope_apply(st->q, kc, pos, D, nH, 1);

        for (int h = 0; h < nH; h++) {
            real_t *qh = st->q + h*hd, mx = -1e30f;
            for (int s = 0; s <= pos; s++) {
                real_t *kh = st->k_cache + l*S*D + s*D + h*hd, sc = 0;
                for (int i = 0; i < hd; i++) sc += qh[i] * kh[i];
                scores[s] = sc * inv_sq;
                if (scores[s] > mx) mx = scores[s];
            }
            real_t sum = 0;
            for (int s = 0; s <= pos; s++) { scores[s] = (real_t)exp((double)(scores[s] - mx)); sum += scores[s]; }
            for (int s = 0; s <= pos; s++) scores[s] /= sum;
            for (int i = 0; i < hd; i++) {
                real_t acc = 0;
                for (int s = 0; s <= pos; s++) acc += scores[s] * st->v_cache[l*S*D + s*D + h*hd + i];
                st->att[h*hd + i] = acc;
            }
        }
        proj_kv_layer(st->xb, st->att, w->wo, qw ? &qw->wo : NULL, l, D, D, st->qx_scratch, use_int8);
        for (int i = 0; i < D; i++) st->x[i] += st->xb[i];
        rmsnorm_fwd(st->xb, NULL, st->x, w->rms_ffn + l*D, D);
        proj_kv_layer(st->h1, st->xb, w->w1, qw ? &qw->w1 : NULL, l, H, D, st->qx_scratch, use_int8);
        proj_kv_layer(st->h3, st->xb, w->w3, qw ? &qw->w3 : NULL, l, H, D, st->qx_scratch, use_int8);
        for (int i = 0; i < H; i++) st->hact[i] = (st->h1[i] / ((real_t)1.0 + (real_t)exp(-(double)st->h1[i]))) * st->h3[i];
        proj_kv_layer(st->xb, st->hact, w->w2, qw ? &qw->w2 : NULL, l, D, H, st->qx_scratch, use_int8);
        for (int i = 0; i < D; i++) st->x[i] += st->xb[i];
    }
    rmsnorm_fwd(st->xb, NULL, st->x, w->rms_final, D);
    if (use_int8 && qw) matmul_q8(st->logits, st->xb, &qw->lm_head, st->qx_scratch);
    else matmul_fwd(st->logits, st->xb, w->lm_head, V, D);
    free(scores);
    return st->logits;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 6. ADAMW OPTIMIZER, GRADIENT CHECKER, TRAINER & BENCHMARK
 * ═══════════════════════════════════════════════════════════════════════════ */

static void adamw_step(ParamBuf *w, const ParamBuf *g, ParamBuf *m, ParamBuf *v, int step, real_t lr) {
    double b1 = 0.9, b2 = 0.999, eps = 1e-8, wd = 0.01;
    double bc1 = 1.0 - pow(b1, step), bc2 = 1.0 - pow(b2, step);
    for (size_t i = 0; i < w->n_params; i++) {
        double gi = (double)g->data[i];
        double mi = b1 * (double)m->data[i] + (1.0 - b1) * gi;
        double vi = b2 * (double)v->data[i] + (1.0 - b2) * gi * gi;
        m->data[i] = (real_t)mi;
        v->data[i] = (real_t)vi;
        double mh = mi / bc1, vh = vi / bc2;
        w->data[i] -= (real_t)((double)lr * (mh / (sqrt(vh) + eps) + wd * (double)w->data[i]));
    }
}

static int run_checks(void) {
    printf("[nanollm] Running BPE, KV-cache parity, INT8 matmul, and finite-difference gradient checks...\n");

    /* 1. BPE round-trip test */
    const char *sample = "attention is all you need! rotary position embeddings and quantized kernels.";
    BpeTokenizer bpe;
    bpe_train(&bpe, (const uint8_t *)sample, (int)strlen(sample), 280);
    int enc[256]; uint8_t dec[256];
    int n_tok = bpe_encode(&bpe, (const uint8_t *)sample, (int)strlen(sample), enc, 256);
    int n_dec = bpe_decode(&bpe, enc, n_tok, dec, 256);
    if (n_dec != (int)strlen(sample) || strcmp((const char *)dec, sample) != 0) {
        fprintf(stderr, "FAIL: BPE round-trip mismatch\n"); return 1;
    }
    printf("  [PASS] BPE compression: %zu bytes -> %d tokens (vocab=%d, lossless)\n", strlen(sample), n_tok, bpe.vocab_size);

    /* 2. Tiny 2-layer Transformer for exact layer-by-layer checks */
    Config c = { .vocab_size = 16, .dim = 16, .hidden_dim = 32, .n_layers = 2, .n_heads = 2, .seq_len = 8 };
    ParamBuf w, g;
    alloc_params(&w, &c); alloc_params(&g, &c);
    init_weights(&w, &c);

    int tokens[6]  = { 3, 7, 1, 12, 5, 9 };
    int targets[6] = { 7, 1, 12, 5, 9, 2 };
    int T = 6;
    TrainCache ac;
    alloc_cache(&ac, &c, T);
    real_t loss0 = forward_train(&c, &w, tokens, targets, T, &ac);
    backward_train(&c, &w, tokens, targets, T, &ac, &g);

    /* 3. KV-Cache vs full-sequence forward parity */
    KVCacheState kv; alloc_kv_state(&kv, &c);
    double max_kv_diff = 0.0;
    for (int t = 0; t < T; t++) {
        real_t *lg_kv = forward_token_kv(&c, &w, NULL, &kv, tokens[t], t, 0);
        for (int v = 0; v < c.vocab_size; v++) {
            double d = fabs((double)lg_kv[v] - (double)ac.logits[t * c.vocab_size + v]);
            if (d > max_kv_diff) max_kv_diff = d;
        }
    }
    if (max_kv_diff > 1e-5) { fprintf(stderr, "FAIL: KV-cache mismatch %.3e\n", max_kv_diff); return 1; }
    printf("  [PASS] KV-Cache vs Full Forward max logit diff: %.3e\n", max_kv_diff);

    /* 4. INT8 vs FP32 matmul parity */
    QuantWeights qw; build_quant_weights(&qw, &c, &w);
    KVCacheState kv_q; alloc_kv_state(&kv_q, &c);
    real_t *lg_fp = kv.logits; /* already at last token */
    for (int t = 0; t < T; t++) forward_token_kv(&c, &w, &qw, &kv_q, tokens[t], t, 1);
    double num = 0, n1 = 0, n2 = 0;
    for (int v = 0; v < c.vocab_size; v++) {
        num += (double)lg_fp[v] * (double)kv_q.logits[v];
        n1 += (double)lg_fp[v] * (double)lg_fp[v];
        n2 += (double)kv_q.logits[v] * (double)kv_q.logits[v];
    }
    double cos_sim = num / (sqrt(n1 * n2) + 1e-12);
    if (cos_sim < 0.99) { fprintf(stderr, "FAIL: INT8 cosine similarity %.5f\n", cos_sim); return 1; }
    printf("  [PASS] INT8 Quantized Transformer cosine similarity vs FP32: %.6f\n", cos_sim);

    /* 5. Finite-difference numerical gradient check on EVERY parameter group */
    struct { const char *name; size_t off; size_t len; } groups[] = {
        {"tok_emb",   (size_t)(w.tok_emb   - w.data), (size_t)c.vocab_size * c.dim},
        {"rms_att",   (size_t)(w.rms_att   - w.data), (size_t)c.n_layers * c.dim},
        {"wq",        (size_t)(w.wq        - w.data), (size_t)c.n_layers * c.dim * c.dim},
        {"wk",        (size_t)(w.wk        - w.data), (size_t)c.n_layers * c.dim * c.dim},
        {"wv",        (size_t)(w.wv        - w.data), (size_t)c.n_layers * c.dim * c.dim},
        {"wo",        (size_t)(w.wo        - w.data), (size_t)c.n_layers * c.dim * c.dim},
        {"rms_ffn",   (size_t)(w.rms_ffn   - w.data), (size_t)c.n_layers * c.dim},
        {"w1",        (size_t)(w.w1        - w.data), (size_t)c.n_layers * c.hidden_dim * c.dim},
        {"w2",        (size_t)(w.w2        - w.data), (size_t)c.n_layers * c.dim * c.hidden_dim},
        {"w3",        (size_t)(w.w3        - w.data), (size_t)c.n_layers * c.hidden_dim * c.dim},
        {"rms_final", (size_t)(w.rms_final - w.data), (size_t)c.dim},
        {"lm_head",   (size_t)(w.lm_head   - w.data), (size_t)c.vocab_size * c.dim},
    };
    double eps = sizeof(real_t) == 8 ? 1e-6 : 5e-3;
    double tol = sizeof(real_t) == 8 ? 1e-6 : 5e-2;
    double global_max_err = 0.0;
    for (int gi = 0; gi < 12; gi++) {
        double max_abs = 0.0, max_rel = 0.0;
        int samples = (int)(groups[gi].len < 12 ? groups[gi].len : 12);
        for (int s = 0; s < samples; s++) {
            size_t idx = groups[gi].off + (size_t)((s * 37) % (int)groups[gi].len);
            real_t orig = w.data[idx];
            w.data[idx] = (real_t)((double)orig + eps);
            real_t lp = forward_train(&c, &w, tokens, targets, T, &ac);
            w.data[idx] = (real_t)((double)orig - eps);
            real_t lm = forward_train(&c, &w, tokens, targets, T, &ac);
            w.data[idx] = orig;

            double num_g = ((double)lp - (double)lm) / (2.0 * eps);
            double ana_g = (double)g.data[idx];
            double ad = fabs(num_g - ana_g);
            double rd = ad / (fabs(num_g) + fabs(ana_g) + 1e-8);
            if (ad > max_abs) max_abs = ad;
            if (rd > max_rel && ad > 1e-9) max_rel = rd;
        }
        if (max_abs > global_max_err) global_max_err = max_abs;
        printf("  [GRAD] %-10s max_abs=%.3e max_rel=%.3e\n", groups[gi].name, max_abs, max_rel);
        if (max_abs > tol && max_rel > tol) {
            fprintf(stderr, "FAIL: Gradient drift on %s exceeded tol %.2e!\n", groups[gi].name, tol);
            return 1;
        }
    }
    printf("[nanollm] ALL CHECKS PASSED (loss=%.4f, dtype=%s, max_grad_err=%.3e < %.1e)\n",
           (double)loss0, sizeof(real_t) == 8 ? "FP64" : "FP32", global_max_err, tol);

    free_cache(&ac); free_kv_state(&kv); free_kv_state(&kv_q); free_quant_weights(&qw);
    free(w.data); free(g.data);
    return 0;
}

static void run_train_demo(void) {
    const char *corpus =
        "To be, or not to be, that is the question: whether 'tis nobler in the mind to suffer "
        "the slings and arrows of outrageous fortune, or to take arms against a sea of troubles. "
        "Systems engineering packs zero dependencies into fast deterministic silicon.\n";
    BpeTokenizer bpe;
    bpe_train(&bpe, (const uint8_t *)corpus, (int)strlen(corpus), 300);
    int all_toks[512];
    int total_t = bpe_encode(&bpe, (const uint8_t *)corpus, (int)strlen(corpus), all_toks, 512);

    Config c = { .vocab_size = bpe.vocab_size, .dim = 64, .hidden_dim = 128, .n_layers = 2, .n_heads = 4, .seq_len = 64 };
    ParamBuf w, g, m, v;
    alloc_params(&w, &c); alloc_params(&g, &c); alloc_params(&m, &c); alloc_params(&v, &c);
    init_weights(&w, &c);

    int T = total_t - 1 < 48 ? total_t - 1 : 48;
    TrainCache ac; alloc_cache(&ac, &c, T);
    double t0 = now_sec();
    for (int step = 1; step <= 80; step++) {
        real_t loss = forward_train(&c, &w, all_toks, all_toks + 1, T, &ac);
        backward_train(&c, &w, all_toks, all_toks + 1, T, &ac, &g);
        adamw_step(&w, &g, &m, &v, step, (real_t)3e-3);
        if (step == 1 || step % 20 == 0) printf("  [train] step=%3d loss=%.4f\n", step, (double)loss);
    }
    double dt = now_sec() - t0;
    printf("  [train] 80 steps x %d tokens in %.3fs (%.0f tok/s, AVX2=%d)\n", T, dt, (80.0 * T) / dt, USE_AVX2);

    /* Autoregressive INT8 KV-cache generation */
    QuantWeights qw; build_quant_weights(&qw, &c, &w);
    KVCacheState kv; alloc_kv_state(&kv, &c);
    int gen[32], ngen = 0;
    int tok = all_toks[0];
    for (int pos = 0; pos < 24; pos++) {
        gen[ngen++] = tok;
        real_t *lg = forward_token_kv(&c, &w, &qw, &kv, tok, pos, 1);
        int best = 0;
        for (int i = 1; i < c.vocab_size; i++) if (lg[i] > lg[best]) best = i;
        tok = best;
    }
    uint8_t out_txt[512];
    bpe_decode(&bpe, gen, ngen, out_txt, 512);
    printf("  [INT8 KV-Cache Gen] \"%s\"\n", out_txt);
    free_cache(&ac); free_kv_state(&kv); free_quant_weights(&qw);
    free(w.data); free(g.data); free(m.data); free(v.data);
}

static void run_bench(void) {
    int rows = 512, cols = 512, iters = 400;
    real_t *W = (real_t *)malloc((size_t)rows * cols * sizeof(real_t));
    real_t *x = (real_t *)malloc((size_t)cols * sizeof(real_t));
    real_t *y = (real_t *)malloc((size_t)rows * sizeof(real_t));
    for (int i = 0; i < rows * cols; i++) W[i] = rand_norm(0.1f);
    for (int i = 0; i < cols; i++) x[i] = rand_norm(1.0f);

    Q8Matrix qm = { .rows = rows, .cols = cols, .q = (int8_t *)malloc((size_t)rows * cols), .scales = (float *)malloc((size_t)rows * sizeof(float)) };
    quantize_rows_q8(qm.q, qm.scales, W, rows, cols);
    int8_t *qx = (int8_t *)malloc((size_t)cols);

    double t0 = now_sec();
    for (int i = 0; i < iters; i++) matmul_fwd(y, x, W, rows, cols);
    double t1 = now_sec();
    for (int i = 0; i < iters; i++) matmul_q8(y, x, &qm, qx);
    double t2 = now_sec();

    double flops = 2.0 * rows * cols * iters;
    printf("[nanollm bench] %dx%d matmul (AVX2=%d): FP32=%.2f GFLOP/s, INT8=%.2f GOPS\n",
           rows, cols, USE_AVX2, flops / ((t1 - t0) * 1e9), flops / ((t2 - t1) * 1e9));
    free(W); free(x); free(y); free(qm.q); free(qm.scales); free(qx);
}

int main(int argc, char **argv) {
    int do_check = 0, do_train = 0, do_bench = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--check") == 0) do_check = 1;
        else if (strcmp(argv[i], "--train") == 0) do_train = 1;
        else if (strcmp(argv[i], "--bench") == 0) do_bench = 1;
    }
    if (!do_check && !do_train && !do_bench) { do_check = 1; do_train = 1; do_bench = 1; }
    if (do_check && run_checks() != 0) return 1;
    if (do_train) run_train_demo();
    if (do_bench) run_bench();
    return 0;
}
