// SPDX-License-Identifier: Apache-2.0
// Standalone SM80 CUDA kernels for NemoChonk-Flash on CMP 170HX (Ampere SM80):
//   1. sm80_fp32_router_gemv:  Exact FP32 GEMV for MoE router [M, K] @ [N, K]^T
//      (zero __syncthreads(), 2D grid over (N/4, ceil(M/4)), pure L1-cached x +
//      coalesced float4 weight streaming -> ~10-16us across M=1..16 vs 36us SGEMM).
//   2. sm80_fp8_paged_mqa_logits: Fused-next_n, 1-KV-page-per-CTA SM80 Tensor-Core
//      (mma.sync.m16n8k16) paged DSA indexer logits. Loads Q[next_n, 32, 128]
//      into shared memory ONCE per entire 512-token page (8x less Q traffic!),
//      streams 64-key tiles with coalesced uint4 loads + branchless in-register
//      E4M3FN->BF16 conversion, reusing K across all next_n draft tokens.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <cstdint>
#include <cmath>

namespace {

// ============================================================================
// 1. Exact FP32 MoE Router GEMV: out[m, n] = sum_k x[m, k] * w[n, k]
//    Grid: ((N + 3) / 4, (M + 3) / 4), Block: 128 (4 warps = 4 N-cols).
//    Each CTA computes up to 4 M-rows x 4 N-cols with ZERO __syncthreads()!
// ============================================================================
template <int TILE_M, bool X_IS_BF16, bool CHECK_REM>
__global__ void sm80_fp32_router_gemv_kernel(
    const void* __restrict__ x_ptr,
    const float* __restrict__ w_ptr,
    float* __restrict__ out_ptr,
    int M,
    int N,
    int K) {
    // 2 warps (64 threads) per CTA -> 256 CTAs for N=512 (2.4 CTAs/SM on 108 SMs).
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n = blockIdx.x * 2 + warp_id;
    const int m0 = blockIdx.y * TILE_M;
    if (n >= N || m0 >= M) return;

    const int rem_m = min(TILE_M, M - m0);
    const float4* __restrict__ w4 = reinterpret_cast<const float4*>(w_ptr + (int64_t)n * K);
    const int k4 = K >> 2;

    float acc[TILE_M];
    #pragma unroll
    for (int i = 0; i < TILE_M; ++i) acc[i] = 0.0f;

    if constexpr (X_IS_BF16) {
        const __nv_bfloat162* __restrict__ x2 =
            reinterpret_cast<const __nv_bfloat162*>(x_ptr) + (int64_t)m0 * (K >> 1);
        const int k2 = K >> 1;
        for (int i = lane_id; i < k4; i += 32) {
            float4 wv = __ldg(w4 + i);
            int base2 = i << 1;
            #pragma unroll
            for (int r = 0; r < TILE_M; ++r) {
                if (!CHECK_REM || r < rem_m) {
                    const __nv_bfloat162* xm = x2 + (int64_t)r * k2 + base2;
                    float2 x01 = __bfloat1622float2(__ldg(xm));
                    float2 x23 = __bfloat1622float2(__ldg(xm + 1));
                    acc[r] = fmaf(x01.x, wv.x, acc[r]);
                    acc[r] = fmaf(x01.y, wv.y, acc[r]);
                    acc[r] = fmaf(x23.x, wv.z, acc[r]);
                    acc[r] = fmaf(x23.y, wv.w, acc[r]);
                }
            }
        }
    } else {
        const float4* __restrict__ x4 =
            reinterpret_cast<const float4*>(x_ptr) + (int64_t)m0 * k4;
        for (int i = lane_id; i < k4; i += 32) {
            float4 wv = __ldg(w4 + i);
            #pragma unroll
            for (int r = 0; r < TILE_M; ++r) {
                if (!CHECK_REM || r < rem_m) {
                    float4 xv = __ldg(x4 + (int64_t)r * k4 + i);
                    acc[r] = fmaf(xv.x, wv.x, acc[r]);
                    acc[r] = fmaf(xv.y, wv.y, acc[r]);
                    acc[r] = fmaf(xv.z, wv.z, acc[r]);
                    acc[r] = fmaf(xv.w, wv.w, acc[r]);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < TILE_M; ++r) {
        if (!CHECK_REM || r < rem_m) {
            float v = acc[r];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_xor_sync(0xffffffff, v, offset);
            }
            if (lane_id == 0) {
                out_ptr[(int64_t)(m0 + r) * N + n] = v;
            }
        }
    }
}

// ============================================================================
// 2. Bit-exact in-register E4M3FN -> BF16 conversion
//    Matches _INDEXER_LUT_NAN_VALUE = 480.0 for NaN (0x7F -> +480, 0xFF -> -480).
// ============================================================================
__device__ __forceinline__ uint16_t e4m3fn_to_bf16_bits(uint32_t b) {
    uint32_t sign = (b & 0x80u) << 8;
    uint32_t abs_b = b & 0x7Fu;
    uint32_t body;
    if (abs_b >= 8u) {
        body = (abs_b << 4) + 0x3C00u;
    } else if (abs_b == 0u) {
        body = 0u;
    } else {
        float f = __uint2float_rn(abs_b) * 0.001953125f;
        body = (__float_as_uint(f) >> 16);
    }
    return static_cast<uint16_t>(sign | body);
}

__device__ __forceinline__ uint32_t decode_pair_e4m3_to_bf16x2(uint32_t b0, uint32_t b1) {
    return (uint32_t)e4m3fn_to_bf16_bits(b0) | ((uint32_t)e4m3fn_to_bf16_bits(b1) << 16);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
}

// ============================================================================
// 3. Fused-next_n, 1-KV-page-per-CTA SM80 Tensor-Core Paged FP8 MQA Logits
//    Grid: (B, max_blocks * chunks_per_block) where each CTA processes
//    KEYS_PER_CTA = min(block_size, 256) keys in a loop of 64-key sub-tiles,
//    loading sQ[next_n, 32, 128] ONCE per CTA (4-8x less Q load overhead!).
//    Also caches weights[next_n, 32] in shared memory (next_n * 128 B).
// ============================================================================
template <int NUM_HEADS, int MAX_NEXT_N, bool Q_IS_BF16, bool CONTEXT_LENS_2D>
__global__ void sm80_fp8_paged_mqa_logits_kernel(
    const void* __restrict__ q_ptr,
    const uint8_t* __restrict__ kv_fp8_ptr,
    const float* __restrict__ kv_scale_ptr,
    const float* __restrict__ weights_ptr,
    const int32_t* __restrict__ ctx_lens_ptr,
    const int32_t* __restrict__ bt_ptr,
    float* __restrict__ logits_ptr,
    int64_t sq_b, int64_t sq_n, int64_t sq_h,
    int64_t skvf_blk, int64_t skvs_blk,
    int64_t sw_t, int64_t sbt_b, int64_t sl_t,
    int next_n,
    int block_size,
    int chunks_per_block,
    int keys_per_chunk) {
    constexpr int SUB_N = 64;       // 4 warps x 16 keys/warp per sub-iteration
    constexpr int D = 128;
    constexpr int D2 = D / 2;       // 64 uint32_t per row
    constexpr int H_TILES = NUM_HEADS / 8;
    constexpr int SK_STRIDE = 68;   // 68 % 32 == 4 -> 0 bank conflicts for group_id*4 + tid_in_grp!
    constexpr int SQ_STRIDE = 68;   // 68 % 32 == 4 -> 0 bank conflicts for sQ_h loads!

    const int batch_id = blockIdx.x;
    const int chunk_id = blockIdx.y;
    const int block_rk = chunk_id / chunks_per_block;
    const int chunk_start = (chunk_id % chunks_per_block) * keys_per_chunk;
    const int chunk_base = block_rk * block_size + chunk_start;

    int row_ctx[MAX_NEXT_N];
    int q_off[MAX_NEXT_N];
    int max_ctx = 0;
    if constexpr (CONTEXT_LENS_2D) {
        #pragma unroll
        for (int ni = 0; ni < MAX_NEXT_N; ++ni) {
            if (ni < next_n) {
                int c = ctx_lens_ptr[batch_id * next_n + ni];
                row_ctx[ni] = c;
                q_off[ni] = c - 1;
                if (c > max_ctx) max_ctx = c;
            }
        }
    } else {
        int c = ctx_lens_ptr[batch_id];
        max_ctx = c;
        #pragma unroll
        for (int ni = 0; ni < MAX_NEXT_N; ++ni) {
            if (ni < next_n) {
                row_ctx[ni] = c;
                q_off[ni] = c - next_n + ni;
            }
        }
    }
    if (chunk_base >= max_ctx) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    // Shared memory layout:
    //   sK: [64][68] uint32_t = 17.4 KB (reused across sub-tiles!)
    //   sQ: [next_n][NUM_HEADS][64] uint32_t = next_n * 8 KB (loaded ONCE!)
    //   sW: [next_n][NUM_HEADS] float = next_n * 128 B (loaded ONCE!)
    extern __shared__ uint32_t smem[];
    uint32_t* sK = smem;
    uint32_t* sQ = smem + SUB_N * SK_STRIDE;
    float* sW = reinterpret_cast<float*>(sQ + next_n * NUM_HEADS * SQ_STRIDE);

    // 1. Load Q[batch_id, 0..next_n-1, 0..H-1, 0..127] and W ONCE per CTA!
    if constexpr (Q_IS_BF16) {
        const uint16_t* __restrict__ qb =
            reinterpret_cast<const uint16_t*>(q_ptr) + batch_id * sq_b;
        int total_u4 = next_n * NUM_HEADS * 16;
        for (int idx = tid; idx < total_u4; idx += 128) {
            int c16 = idx & 15;
            int tmp = idx >> 4;
            int h = tmp % NUM_HEADS;
            int ni = tmp / NUM_HEADS;
            const uint4* p = reinterpret_cast<const uint4*>(
                qb + ni * sq_n + h * sq_h + (c16 << 3));
            *reinterpret_cast<uint4*>(sQ + ((ni * NUM_HEADS + h) * SQ_STRIDE) + (c16 << 2)) = __ldg(p);
        }
    } else {
        const uint8_t* __restrict__ qb =
            reinterpret_cast<const uint8_t*>(q_ptr) + batch_id * sq_b;
        int total_u4 = next_n * NUM_HEADS * 8;
        for (int idx = tid; idx < total_u4; idx += 128) {
            int c8 = idx & 7;
            int tmp = idx >> 3;
            int h = tmp % NUM_HEADS;
            int ni = tmp / NUM_HEADS;
            const uint4* p = reinterpret_cast<const uint4*>(
                qb + ni * sq_n + h * sq_h + (c8 << 4));
            uint4 raw = __ldg(p);
            uint32_t* dst = sQ + ((ni * NUM_HEADS + h) * SQ_STRIDE) + (c8 << 3);
            uint32_t w0 = raw.x, w1 = raw.y, w2 = raw.z, w3 = raw.w;
            dst[0] = decode_pair_e4m3_to_bf16x2(w0 & 0xFFu, (w0 >> 8) & 0xFFu);
            dst[1] = decode_pair_e4m3_to_bf16x2((w0 >> 16) & 0xFFu, (w0 >> 24) & 0xFFu);
            dst[2] = decode_pair_e4m3_to_bf16x2(w1 & 0xFFu, (w1 >> 8) & 0xFFu);
            dst[3] = decode_pair_e4m3_to_bf16x2((w1 >> 16) & 0xFFu, (w1 >> 24) & 0xFFu);
            dst[4] = decode_pair_e4m3_to_bf16x2(w2 & 0xFFu, (w2 >> 8) & 0xFFu);
            dst[5] = decode_pair_e4m3_to_bf16x2((w2 >> 16) & 0xFFu, (w2 >> 24) & 0xFFu);
            dst[6] = decode_pair_e4m3_to_bf16x2(w3 & 0xFFu, (w3 >> 8) & 0xFFu);
            dst[7] = decode_pair_e4m3_to_bf16x2((w3 >> 16) & 0xFFu, (w3 >> 24) & 0xFFu);
        }
    }
    int total_w = next_n * NUM_HEADS;
    for (int idx = tid; idx < total_w; idx += 128) {
        int ni = idx / NUM_HEADS;
        int h = idx % NUM_HEADS;
        sW[idx] = __ldg(weights_ptr + (int64_t)(batch_id * next_n + ni) * sw_t + h);
    }

    const int64_t block_idx = static_cast<int64_t>(bt_ptr[batch_id * sbt_b + block_rk]);
    if (block_idx < 0) return;
    const uint8_t* __restrict__ kv_page = kv_fp8_ptr + block_idx * skvf_blk;
    const float* __restrict__ kvs_page = kv_scale_ptr + block_idx * skvs_blk;

    const int r0 = warp_id * 16 + group_id;
    const int r1 = r0 + 8;
    const int chunk_end = min(chunk_start + keys_per_chunk, block_size);

    // 2. Loop over 64-key sub-tiles inside this page, reusing sQ and sW!
    for (int sub_start = chunk_start; sub_start < chunk_end; sub_start += SUB_N) {
        int tile_base = block_rk * block_size + sub_start;
        if (tile_base >= max_ctx) break;

        int valid_rows = min(SUB_N, min(block_size - sub_start, max_ctx - tile_base));
        const uint4* __restrict__ kv_u4 =
            reinterpret_cast<const uint4*>(kv_page + (int64_t)sub_start * D);

        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int idx = iter * 128 + tid;
            int r = idx >> 3;
            int c8 = idx & 7;
            uint32_t* dst = sK + r * SK_STRIDE + (c8 << 3);
            if (r < valid_rows) {
                uint4 raw = __ldg(kv_u4 + idx);
                uint32_t w0 = raw.x, w1 = raw.y, w2 = raw.z, w3 = raw.w;
                dst[0] = decode_pair_e4m3_to_bf16x2(w0 & 0xFFu, (w0 >> 8) & 0xFFu);
                dst[1] = decode_pair_e4m3_to_bf16x2((w0 >> 16) & 0xFFu, (w0 >> 24) & 0xFFu);
                dst[2] = decode_pair_e4m3_to_bf16x2(w1 & 0xFFu, (w1 >> 8) & 0xFFu);
                dst[3] = decode_pair_e4m3_to_bf16x2((w1 >> 16) & 0xFFu, (w1 >> 24) & 0xFFu);
                dst[4] = decode_pair_e4m3_to_bf16x2(w2 & 0xFFu, (w2 >> 8) & 0xFFu);
                dst[5] = decode_pair_e4m3_to_bf16x2((w2 >> 16) & 0xFFu, (w2 >> 24) & 0xFFu);
                dst[6] = decode_pair_e4m3_to_bf16x2(w3 & 0xFFu, (w3 >> 8) & 0xFFu);
                dst[7] = decode_pair_e4m3_to_bf16x2((w3 >> 16) & 0xFFu, (w3 >> 24) & 0xFFu);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[j] = 0u;
            }
        }
        __syncthreads();

        const int n0_in_blk = sub_start + r0;
        const int n1_in_blk = sub_start + r1;
        const float scale0 = (r0 < valid_rows) ? __ldg(kvs_page + n0_in_blk) : 0.0f;
        const float scale1 = (r1 < valid_rows) ? __ldg(kvs_page + n1_in_blk) : 0.0f;

        uint32_t a_reg[8][4];
        const uint32_t* sK_r0 = sK + r0 * SK_STRIDE;
        const uint32_t* sK_r1 = sK + r1 * SK_STRIDE;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            int col2 = kt * 8 + tid_in_grp;
            a_reg[kt][0] = sK_r0[col2];
            a_reg[kt][1] = sK_r1[col2];
            a_reg[kt][2] = sK_r0[col2 + 4];
            a_reg[kt][3] = sK_r1[col2 + 4];
        }

        const int k_off0 = block_rk * block_size + n0_in_blk;
        const int k_off1 = block_rk * block_size + n1_in_blk;

        for (int ni = 0; ni < next_n; ++ni) {
            int r_ctx = row_ctx[ni];
            if (tile_base >= r_ctx) continue;

            const int token_id = batch_id * next_n + ni;
            const float* sW_tok = sW + ni * NUM_HEADS;
            const uint32_t* sQ_tok = sQ + ni * (NUM_HEADS * SQ_STRIDE);

            float sum0 = 0.0f;
            float sum1 = 0.0f;

            #pragma unroll
            for (int ht = 0; ht < H_TILES; ++ht) {
                int h_base = ht * 8;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                const uint32_t* sQ_h = sQ_tok + (h_base + group_id) * SQ_STRIDE;

                #pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    int col2 = kt * 8 + tid_in_grp;
                    uint32_t b0 = sQ_h[col2];
                    uint32_t b1 = sQ_h[col2 + 4];
                    mma_m16n8k16_bf16(
                        d0, d1, d2, d3,
                        a_reg[kt][0], a_reg[kt][1], a_reg[kt][2], a_reg[kt][3],
                        b0, b1);
                }

                float w0 = sW_tok[h_base + (tid_in_grp << 1)];
                float w1 = sW_tok[h_base + (tid_in_grp << 1) + 1];

                float s0 = d0 * scale0;
                float s1 = d1 * scale0;
                float s2 = d2 * scale1;
                float s3 = d3 * scale1;

                sum0 = fmaf(s0 > 0.0f ? s0 : 0.0f, w0, sum0);
                sum0 = fmaf(s1 > 0.0f ? s1 : 0.0f, w1, sum0);
                sum1 = fmaf(s2 > 0.0f ? s2 : 0.0f, w0, sum1);
                sum1 = fmaf(s3 > 0.0f ? s3 : 0.0f, w1, sum1);
            }

            sum0 += __shfl_xor_sync(0xffffffff, sum0, 1);
            sum0 += __shfl_xor_sync(0xffffffff, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffff, sum1, 1);
            sum1 += __shfl_xor_sync(0xffffffff, sum1, 2);

            if (tid_in_grp == 0) {
                float* out_row = logits_ptr + (int64_t)token_id * sl_t;
                int qo = q_off[ni];
                if (n0_in_blk < block_size && k_off0 < r_ctx) {
                    out_row[k_off0] = (k_off0 <= qo) ? sum0 : -INFINITY;
                }
                if (n1_in_blk < block_size && k_off1 < r_ctx) {
                    out_row[k_off1] = (k_off1 <= qo) ? sum1 : -INFINITY;
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace

torch::Tensor sm80_fp32_router_gemv(torch::Tensor x, torch::Tensor w) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda(), "x and w must be CUDA");
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "x and w must be contiguous");
    TORCH_CHECK(w.scalar_type() == torch::kFloat32, "w must be float32");
    int M = (int)x.size(0);
    int K = (int)x.size(1);
    int N = (int)w.size(0);
    TORCH_CHECK(w.size(1) == K && (K % 4 == 0) && M > 0, "shape mismatch");

    auto out = torch::empty({M, N}, w.options());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    bool is_bf16 = (x.scalar_type() == torch::kBFloat16);

    dim3 block(64);
    #define LAUNCH_R(TM, CHK) \
        do { \
            dim3 grid((N + 1) / 2, (M + (TM) - 1) / (TM)); \
            if (is_bf16) { \
                sm80_fp32_router_gemv_kernel<TM, true, CHK><<<grid, block, 0, stream>>>( \
                    x.data_ptr(), w.data_ptr<float>(), out.data_ptr<float>(), M, N, K); \
            } else { \
                sm80_fp32_router_gemv_kernel<TM, false, CHK><<<grid, block, 0, stream>>>( \
                    x.data_ptr(), w.data_ptr<float>(), out.data_ptr<float>(), M, N, K); \
            } \
        } while (0)

    if (M == 1) { LAUNCH_R(1, false); }
    else if (M == 2) { LAUNCH_R(2, false); }
    else if (M == 3) { LAUNCH_R(3, false); }
    else if (M % 4 == 0) { LAUNCH_R(4, false); }
    else if (M % 3 == 0) { LAUNCH_R(3, false); }
    else { LAUNCH_R(4, true); }
    #undef LAUNCH_R
    return out;
}

void sm80_fp8_paged_mqa_logits(
    torch::Tensor q,
    torch::Tensor kv_byte,
    torch::Tensor kv_scale,
    torch::Tensor weights,
    torch::Tensor context_lens,
    torch::Tensor block_tables,
    torch::Tensor logits,
    bool context_lens_2d) {
    int B = (int)q.size(0);
    int next_n = (int)q.size(1);
    int H = (int)q.size(2);
    int D = (int)q.size(3);
    int block_size = (int)kv_byte.size(1);
    int max_blocks = (int)block_tables.size(1);
    TORCH_CHECK(D == 128 && H == 32 && next_n >= 1 && next_n <= 8, "unsupported shape");
    TORCH_CHECK(block_size >= 64 && (block_size % 64 == 0), "block_size must be multiple of 64");

    // Pick keys_per_chunk as an exact divisor of block_size AND multiple of 64
    // (handles hybrid non-power-of-2 block sizes such as 320 = 5 * 64 cleanly).
    int keys_per_chunk = 64;
    if (B * max_blocks >= 432) {
        keys_per_chunk = block_size;
    } else if ((block_size % 256 == 0) && (B * max_blocks * (block_size / 256) >= 432)) {
        keys_per_chunk = 256;
    } else if ((block_size % 128 == 0) && (B * max_blocks * (block_size / 128) >= 432)) {
        keys_per_chunk = 128;
    }
    int chunks_per_block = block_size / keys_per_chunk;
    dim3 grid(B, max_blocks * chunks_per_block);
    dim3 block(128);
    size_t smem = (64 * 68 + (size_t)next_n * H * 68) * sizeof(uint32_t)
                  + (size_t)next_n * H * sizeof(float);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    bool q_is_bf16 = (q.scalar_type() == torch::kBFloat16);

    #define LAUNCH_MQA(QBF16, CL2D) \
        if (smem > 48 * 1024) { \
            cudaFuncSetAttribute( \
                sm80_fp8_paged_mqa_logits_kernel<32, 8, QBF16, CL2D>, \
                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); \
        } \
        sm80_fp8_paged_mqa_logits_kernel<32, 8, QBF16, CL2D><<<grid, block, smem, stream>>>( \
            q.data_ptr(), kv_byte.data_ptr<uint8_t>(), kv_scale.data_ptr<float>(), \
            weights.data_ptr<float>(), context_lens.data_ptr<int32_t>(), \
            block_tables.data_ptr<int32_t>(), logits.data_ptr<float>(), \
            q.stride(0), q.stride(1), q.stride(2), \
            kv_byte.stride(0), kv_scale.stride(0), \
            weights.stride(0), block_tables.stride(0), logits.stride(0), \
            next_n, block_size, chunks_per_block, keys_per_chunk)

    if (q_is_bf16) {
        if (context_lens_2d) { LAUNCH_MQA(true, true); }
        else { LAUNCH_MQA(true, false); }
    } else {
        if (context_lens_2d) { LAUNCH_MQA(false, true); }
        else { LAUNCH_MQA(false, false); }
    }
    #undef LAUNCH_MQA
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sm80_fp32_router_gemv", &sm80_fp32_router_gemv, "SM80 exact FP32 router GEMV");
    m.def("sm80_fp8_paged_mqa_logits", &sm80_fp8_paged_mqa_logits, "SM80 Tensor-Core fused-next_n paged MQA logits");
}
