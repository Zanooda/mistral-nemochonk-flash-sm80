# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton fallback for DeepGEMM's fp8_mqa_logits / fp8_paged_mqa_logits."""

import functools
import os

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units
from vllm.v1.attention.ops.fp8_sm80 import get_e4m3fn_bf16_lut

_IS_SM80 = current_platform.is_cuda() and current_platform.get_device_capability() == (
    8,
    0,
)
_SM80_PAGED_MQA_OP = None
_SM80_PAGED_MQA_CHECKED = False


def _get_sm80_paged_mqa_op():
    global _SM80_PAGED_MQA_OP, _SM80_PAGED_MQA_CHECKED
    if not _SM80_PAGED_MQA_CHECKED:
        _SM80_PAGED_MQA_CHECKED = True
        if _IS_SM80 and os.getenv("VLLM_NEMOCHONK_SM80_NATIVE_OPS", "0").strip().lower() in (
            "1",
            "true",
            "yes",
        ):
            try:
                import sm80_nemochonk_ops

                _SM80_PAGED_MQA_OP = sm80_nemochonk_ops.sm80_fp8_paged_mqa_logits
            except Exception:
                _SM80_PAGED_MQA_OP = None
    return _SM80_PAGED_MQA_OP

# Paged decode: num_warps=4 dominated on A100/SM80 across {2,4,8}; the others
# were 1.5–1.7× slower at (num_heads=32, head_dim=128, block_size=64), so
# narrow the sweep to keep autotune from latching onto a bad pick under noise.
#
# Deliberately NOT carrying the `maxnreg=128` cap the prefill configs below do,
# measured on A100 at H=64 D=128 block_size=64 (benchmark_dsv4_sm80.py
# --kernel indexer-paged). Unconstrained the decode kernel takes 136 regs =
# 3 CTAs/SM; the cap reaches 4 CTAs/SM at 2 B of spill, and that trades one
# regime against another rather than winning outright:
#
#   CTAs (B x blocks)  |  15    64   209   418   3344   13376
#   vs uncapped        | +2.4% +1.7% +1.6% -3.7%  -3.4%  -3.5%
#
# The sign follows wave quantization, not latency hiding: 108 SMs hold 324
# concurrent CTAs at 3/SM and 432 at 4/SM, so the cap only pays past ~1.3
# waves (n_compressed >~ 20.7k at batch 1, i.e. >~83k context, or any batched
# decode), and below that the spill and the lost ILP cost ~2%. At the 107k
# batch-1 point that is 0.43 us on a 21-calls-per-step kernel = 0.009 ms/step
# against a ~10.9 ms step, so the win is not worth the mid-context loss. The
# autotune key carries no context length, so the choice cannot be made per
# call site without dropping @triton.autotune here.
_PAGED_AUTOTUNE_CONFIGS = [
    triton.Config({}, num_warps=4, num_stages=ns) for ns in (2, 4)
]

# Prefill: BLOCK_N=128 with num_warps=4 measured fastest at every shape
# swept (M 1..2048, N 2048..131072) -- BN=64 is 1.25-1.40x worse, BN=32 up to
# 2.41x. The autotune key is (num_heads, head_dim), both fixed for a model,
# so a wider sweep cannot adapt per request; it only adds cold-cache JIT.
#
# maxnreg lives in VLLM_INDEXER_LOGITS_MAXNREG (0 = unconstrained, the
# default). It used to be pinned at 128 on the reading that the kernel took
# 132 regs, so 128 bought a 4th CTA/SM "with no spill regression", measured
# 7.7-8.5% faster over (M 8..2048, N 8192..28672) at KV_GROUP=1.
#
# That measurement has expired (rule 47): this kernel now takes 162 regs, so
# 128 is no longer a boundary but a 34-register cut, and it spills 6 B
# unfactored / 14 B with FACTOR_K_SCALE. Re-measured on this tree, the cap is
# neutral-to-worse everywhere and costs 4.0% at the shape serving actually
# runs:
#
#   (M, N, G)      | (8, 8k, 1) (240, 8k, 1) (2048, 8k, 1) (240, 61440, 8)
#   cap 128 vs off |     +6.7%       -0.0%         +1.2%          +4.0%
#
# Sixth confirmation of canon S8: every perturbation that raises resident
# parallelism on this kernel family costs it more than the occupancy buys.
_PREFILL_AUTOTUNE_CONFIGS = [
    triton.Config(
        {"BLOCK_N": 128},
        num_warps=4,
        num_stages=ns,
        maxnreg=int(os.environ.get("VLLM_INDEXER_LOGITS_MAXNREG", "0")) or None,
    )
    for ns in (2, 4)
]

# KV_GROUP is selected by the wrapper from M and N, not autotuned: grouping 8
# tiles per CTA reuses the q/weights load 8x and measures 3.9% faster at the
# 128k prefill shape (7.11 -> 6.84 ms at M=2048, N=28672; G=16 turns back up),
# but only large SM80 prefill grids select it; smaller grids, short contexts,
# and other fallback devices keep the original ungrouped specialization.
#
# The gate used to be `m >= 512`, tuned at M=2048. Query sharding plus the
# logits budget's sub-chunking made the production call M=240, so the
# specialization the warmup path pre-compiles never once ran in serving
# (rule 47). M alone is also the wrong variable: grouping divides the grid's
# N dimension by KV_GROUP, so what decides it is whether the GROUPED grid
# still fills the machine. Measured at maxnreg unconstrained, N >= 16384:
#
#   M x grid_y (grouped CTAs) |    128    480    512  14400
#   grouped vs ungrouped      | +24.8%  -7.5%  -9.2%  -9.9%
#
# The sign flips at one wave (108 SMs x 3 CTAs/SM at 162 regs = 324), which
# is what `_kv_group_min_ctas` computes -- and it gets all four corners right
# where any single M threshold gets at most three.
_KV_GROUP = 8
_KV_GROUP_MIN_N = 16384
_KV_GROUP_CTAS_PER_SM = 3
_PREFILL_BLOCK_N = 128

# Warmup shape mirrors the chunked-prefill regime (small M, long N) so
# autotune picks a tile sized for real serving rather than a launch-overhead-
# dominated dummy grid.
_PREFILL_WARMUP_M = 8
_PREFILL_WARMUP_N = 8192


# NaN bytes pin to +-480 so a NaN cache entry cannot poison the whole
# logits row through the dot product.
_INDEXER_LUT_NAN_VALUE = 480.0


@functools.lru_cache
def _paged_q_bf16_default(device: torch.device) -> bool:
    """Whether to pre-decode q to bf16 on the host for the paged kernel.

    Wins on A100-class parts (the sm80 branch's measurement) but costs ~70%
    on sm86/sm89 at TP4 shapes, so the unset default follows the device; an
    explicit VLLM_INDEXER_PAGED_Q_BF16 value is honored. Cached: the env and
    device do not change within a process.
    """
    raw = os.environ.get("VLLM_INDEXER_PAGED_Q_BF16")
    if raw is not None:
        return raw == "1"
    return (
        torch.cuda.get_device_properties(device).shared_memory_per_block_optin
        >= 160 * 1024
    )


def _get_e4m3fn_bf16_lut(device: torch.device) -> torch.Tensor:
    return get_e4m3fn_bf16_lut(device, nan_value=_INDEXER_LUT_NAN_VALUE)


@triton.jit
def _decode_e4m3fn_bf16_lut(u, lut_ptr):
    return tl.load(lut_ptr + u.to(tl.uint32))


@triton.autotune(
    configs=_PAGED_AUTOTUNE_CONFIGS,
    key=["num_heads", "head_dim", "TILE_N"],
)
@triton.jit
def _fp8_paged_mqa_logits_kernel(
    q_ptr,
    kv_fp8_ptr,
    kv_scale_ptr,
    weights_ptr,
    fp8_lut_ptr,
    context_lens_ptr,
    block_tables_ptr,
    logits_ptr,
    stride_q_b,
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_kvf_block,
    stride_kvf_s,
    stride_kvf_d,
    stride_kvs_block,
    stride_kvs_s,
    stride_w_t,
    stride_w_h,
    stride_bt_b,
    stride_bt_k,
    stride_l_t,
    stride_l_n,
    next_n: tl.constexpr,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    block_size: tl.constexpr,
    NUM_SUBBLOCKS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TILE_N: tl.constexpr,
    Q_IS_BF16: tl.constexpr,
    CONTEXT_LENS_2D: tl.constexpr,
):
    token_id = tl.program_id(0)
    tile_id = tl.program_id(1)

    batch_id = token_id // next_n
    next_n_id = token_id % next_n

    block_rk = tile_id // NUM_SUBBLOCKS
    sub_idx = tile_id % NUM_SUBBLOCKS
    sub_start = sub_idx * TILE_N

    if CONTEXT_LENS_2D:
        # 2D (B, next_n) flattened: exact causal visible length for this token row.
        row_ctx_len = tl.load(context_lens_ptr + token_id)
        q_offset = row_ctx_len - 1
    else:
        context_len = tl.load(context_lens_ptr + batch_id)
        row_ctx_len = context_len
        q_offset = context_len - next_n + next_n_id

    tile_base = block_rk * block_size + sub_start
    if tile_base >= row_ctx_len:
        return

    # int64: unified-KV-pool layer views carry a large block stride (~1e6
    # elements), so int32 `block_idx * stride` wraps once a batch touches
    # roughly >2k pool blocks (long context or concurrent sequences).
    block_idx = tl.load(
        block_tables_ptr + batch_id * stride_bt_b + block_rk * stride_bt_k
    ).to(tl.int64)

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = sub_start + tl.arange(0, TILE_N)
    mask_h = offs_h < num_heads
    mask_d = offs_d < head_dim
    mask_n = offs_n < block_size

    q_base = q_ptr + batch_id * stride_q_b + next_n_id * stride_q_n
    q_offs = offs_h[:, None] * stride_q_h + offs_d[None, :] * stride_q_d
    q_mask = mask_h[:, None] & mask_d[None, :]
    if Q_IS_BF16:
        q = tl.load(q_base + q_offs, mask=q_mask, other=0.0)
    else:
        q = _decode_e4m3fn_bf16_lut(
            tl.load(q_base + q_offs, mask=q_mask, other=0), fp8_lut_ptr
        )

    kvf_base = kv_fp8_ptr + block_idx * stride_kvf_block
    k_byte = tl.load(
        kvf_base + offs_n[:, None] * stride_kvf_s + offs_d[None, :] * stride_kvf_d,
        mask=mask_n[:, None] & mask_d[None, :],
        other=0,
    )
    kvs_base = kv_scale_ptr + block_idx * stride_kvs_block
    k_scale = tl.load(
        kvs_base + offs_n * stride_kvs_s,
        mask=mask_n,
        other=0.0,
    )
    k = _decode_e4m3fn_bf16_lut(k_byte, fp8_lut_ptr)
    # Scale in fp32 after the dot to avoid an extra bf16 round-trip on K.
    s = tl.dot(q, tl.trans(k)) * k_scale[None, :]

    w = tl.load(
        weights_ptr + token_id * stride_w_t + offs_h * stride_w_h,
        mask=mask_h,
        other=0.0,
    )
    s = tl.where(s > 0, s, 0.0) * w[:, None]
    out = tl.sum(s, axis=0)

    k_offset = block_rk * block_size + offs_n
    # Store mask below covers mask_n and the context bound; -inf only has to
    # mask the causal tail inside the written region.
    out = tl.where(k_offset <= q_offset, out, float("-inf"))

    tl.store(
        logits_ptr + token_id.to(tl.int64) * stride_l_t + k_offset * stride_l_n,
        out,
        mask=mask_n & (k_offset < row_ctx_len),
    )


def fp8_paged_mqa_logits_triton(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    clean_logits: bool = True,
) -> torch.Tensor:
    """Triton implementation of DeepGEMM's fp8_paged_mqa_logits.

    Supports both 2D `(B, next_n)` and 1D `(B,)` `context_lens`, and sub-tiles
    blocks larger than 128 tokens so hybrid models (e.g. Mistral 5 GDP + Sparse
    MQA with block_size 256/512) stay within SM80 shared memory.
    """
    B, next_n, num_heads, head_dim = q.shape
    _, block_size, one, d_plus_4 = kv_cache.shape
    assert one == 1
    assert d_plus_4 == head_dim + 4

    context_lens_2d = context_lens.ndim == 2
    if context_lens_2d:
        assert context_lens.shape == (B, next_n), (
            f"Expected context_lens shape {(B, next_n)}, got {tuple(context_lens.shape)}"
        )
        context_lens_flat = context_lens.contiguous().view(-1)
    else:
        context_lens_flat = context_lens.contiguous()

    # Cache layout from `indexer_k_quant_and_cache`: per block, FP8 K bytes
    # (block_size * head_dim) followed by fp32 scales (block_size * 4). The
    # `[NB, block_size, 1, head_dim+4]` shape is a stride trick; re-slice flat.
    # Kernel decodes FP8 from uint8 via LUT (SM80 Triton can't load fp8e4nv).
    num_blocks = kv_cache.shape[0]
    kv_flat = kv_cache.view(num_blocks, -1)
    k_end = block_size * head_dim
    kv_byte = kv_flat[:, :k_end].as_strided(
        (num_blocks, block_size, head_dim),
        (kv_flat.stride(0), head_dim, 1),
    )
    kv_scale = kv_flat[:, k_end:].view(torch.float32)
    q_byte = q.view(torch.uint8)
    q_is_bf16 = _paged_q_bf16_default(q.device)

    if clean_logits:
        logits = torch.full(
            (B * next_n, max_model_len),
            float("-inf"),
            dtype=torch.float32,
            device=q.device,
        )
    else:
        logits = torch.empty(
            (B * next_n, max_model_len), dtype=torch.float32, device=q.device
        )

    num_block_cols = min(block_tables.shape[1], triton.cdiv(max_model_len, block_size))
    # Native SM80 Tensor-Core fused-next_n CUDA kernel: 3.3x faster at B=1 and
    # faster at B=2 (reuses dequantized K across all next_n draft tokens).
    if (
        B <= 2
        and num_heads == 32
        and head_dim == 128
        and 1 <= next_n <= 8
        and block_size >= 64
        and block_size % 64 == 0
        and q_byte.stride(-1) == 1
        and weights.stride(-1) == 1
        and block_tables.stride(-1) == 1
        and logits.stride(-1) == 1
    ):
        sm80_mqa = _get_sm80_paged_mqa_op()
        if sm80_mqa is not None:
            q_in_native = (
                q_byte
                if (q_byte.is_contiguous() and q_byte.data_ptr() % 16 == 0)
                else q_byte.clone(memory_format=torch.contiguous_format)
            )
            bt_view = (
                block_tables
                if block_tables.shape[1] == num_block_cols
                else block_tables[:, :num_block_cols].contiguous()
            )
            sm80_mqa(
                q_in_native,
                kv_byte,
                kv_scale,
                weights,
                context_lens_flat,
                bt_view,
                logits,
                context_lens_2d,
            )
            return logits

    BLOCK_H = max(16, triton.next_power_of_2(num_heads))
    BLOCK_D = triton.next_power_of_2(head_dim)
    TILE_N = min(triton.next_power_of_2(block_size), 128)
    num_subblocks = triton.cdiv(block_size, TILE_N)

    fp8_lut = _get_e4m3fn_bf16_lut(q.device)
    if q_is_bf16:
        q_in = fp8_lut.index_select(0, q_byte.reshape(-1).to(torch.int32)).view(
            q_byte.shape
        )
    else:
        q_in = q_byte
    grid = (B * next_n, num_block_cols * num_subblocks)
    _fp8_paged_mqa_logits_kernel[grid](
        q_in,
        kv_byte,
        kv_scale,
        weights,
        fp8_lut,
        context_lens_flat,
        block_tables,
        logits,
        q_in.stride(0),
        q_in.stride(1),
        q_in.stride(2),
        q_in.stride(3),
        kv_byte.stride(0),
        kv_byte.stride(1),
        kv_byte.stride(2),
        kv_scale.stride(0),
        kv_scale.stride(1),
        weights.stride(0),
        weights.stride(1),
        block_tables.stride(0),
        block_tables.stride(1),
        logits.stride(0),
        logits.stride(1),
        next_n=next_n,
        num_heads=num_heads,
        head_dim=head_dim,
        block_size=block_size,
        NUM_SUBBLOCKS=num_subblocks,
        BLOCK_H=BLOCK_H,
        BLOCK_D=BLOCK_D,
        TILE_N=TILE_N,
        Q_IS_BF16=q_is_bf16,
        CONTEXT_LENS_2D=context_lens_2d,
    )
    return logits


@triton.autotune(
    configs=_PREFILL_AUTOTUNE_CONFIGS,
    # Per-program work is N-independent; key on (heads, dim) only so chunked
    # prefill with varying N doesn't re-tune on every new chunk size.
    key=["num_heads", "head_dim"],
)
@triton.jit
def _fp8_mqa_logits_kernel(
    q_ptr,
    k_ptr,
    k_scale_ptr,
    weights_ptr,
    ks_ptr,
    ke_ptr,
    logits_ptr,
    stride_q_m,
    stride_q_h,
    stride_q_d,
    stride_k_n,
    stride_k_d,
    stride_w_m,
    stride_w_h,
    stride_l_m,
    stride_l_n,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    N,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KV_GROUP: tl.constexpr,
    FACTOR_K_SCALE: tl.constexpr,
):
    # bf16 q/k inputs: the wrapper pre-decodes FP8 → bf16. At compute-bound
    # prefill this is ~2× the in-kernel LUT (LUT lookups contend with the
    # matmul for ALU/regs). Paged-decode keeps the LUT path.
    #
    # Each CTA owns KV_GROUP consecutive BLOCK_N tiles for one query row, so
    # the q tile and weights load once per KV_GROUP tiles instead of once per
    # tile. gridY is huge at long context (N/BLOCK_N), so dividing it by
    # KV_GROUP costs no occupancy.
    m = tl.program_id(0)
    group = tl.program_id(1)

    group_start = group * (KV_GROUP * BLOCK_N)
    ks = tl.load(ks_ptr + m)
    ke = tl.load(ke_ptr + m)

    # Early-exit when this row's `[ks, ke)` range doesn't overlap the whole
    # group. Chunked prefill produces many such all-masked spans per row.
    if (group_start >= ke) | (group_start + KV_GROUP * BLOCK_N <= ks):
        # When `clean_logits=False` the caller skipped the -inf pre-fill, so
        # write -inf here for the early-exit span.
        logits_row_ptr = logits_ptr + m.to(tl.int64) * stride_l_m
        offs_span = group_start + tl.arange(0, BLOCK_N)
        for _ in tl.static_range(KV_GROUP):
            tl.store(
                logits_row_ptr + offs_span * stride_l_n,
                tl.full([BLOCK_N], float("-inf"), dtype=tl.float32),
                mask=offs_span < N,
            )
            offs_span += BLOCK_N
        return

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    mask_h = offs_h < num_heads
    mask_d = offs_d < head_dim

    q = tl.load(
        q_ptr
        + m * stride_q_m
        + offs_h[:, None] * stride_q_h
        + offs_d[None, :] * stride_q_d,
        mask=mask_h[:, None] & mask_d[None, :],
        other=0.0,
    )
    w = tl.load(
        weights_ptr + m * stride_w_m + offs_h * stride_w_h,
        mask=mask_h,
        other=0.0,
    )

    logits_row_ptr = logits_ptr + m.to(tl.int64) * stride_l_m

    # The per-tile liveness branch is kept even though the tl.where below
    # would make a branch-free loop correct: without it Triton software-
    # pipelines the k tiles across the unrolled iterations, and the extra
    # live tiles blow the register budget (5x slower under maxnreg=128,
    # measured). At KV_GROUP=1 this body is exactly the ungrouped kernel.
    for g in tl.static_range(KV_GROUP):
        n_start = group_start + g * BLOCK_N
        offs_n = n_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        if (n_start >= ke) | (n_start + BLOCK_N <= ks):
            tl.store(
                logits_row_ptr + offs_n * stride_l_n,
                tl.full([BLOCK_N], float("-inf"), dtype=tl.float32),
                mask=mask_n,
            )
        else:
            k = tl.load(
                k_ptr + offs_n[:, None] * stride_k_n + offs_d[None, :] * stride_k_d,
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
            )
            k_scale = tl.load(k_scale_ptr + offs_n, mask=mask_n, other=0.0)
            s = tl.dot(q, tl.trans(k))

            # relu is positively homogeneous and k_scale is a quantization
            # magnitude (>= 0), so the scale factors straight out of the head
            # sum: BLOCK_H x BLOCK_N broadcast multiplies become BLOCK_N. The
            # relu's threshold is at zero and a non-negative scale cannot move
            # a sign, so the top-k's SELECTED set is bit-identical; only the
            # sum's rounding order changes (one scaling instead of BLOCK_H).
            if FACTOR_K_SCALE:
                s = tl.where(s > 0, s, 0.0) * w[:, None]
                out = tl.sum(s, axis=0) * k_scale
            else:
                s = s * k_scale[None, :]
                s = tl.where(s > 0, s, 0.0) * w[:, None]
                out = tl.sum(s, axis=0)

            # Store mask covers mask_n; -inf masks [ks, ke) only.
            out = tl.where((offs_n >= ks) & (offs_n < ke), out, float("-inf"))

            tl.store(
                logits_row_ptr + offs_n * stride_l_n,
                out,
                mask=mask_n,
            )


@functools.cache
def _kv_group_min_ctas(device_index: int) -> int:
    return num_compute_units(device_index) * _KV_GROUP_CTAS_PER_SM


def _select_prefill_kv_group(m: int, n: int, device_index: int = 0) -> int:
    if not _IS_SM80 or n < _KV_GROUP_MIN_N:
        return 1
    min_m = int(os.environ.get("VLLM_INDEXER_LOGITS_KV_GROUP_MIN_M", "0"))
    if min_m:
        return _KV_GROUP if m >= min_m else 1
    grouped_ctas = m * triton.cdiv(n, _PREFILL_BLOCK_N * _KV_GROUP)
    if grouped_ctas >= _kv_group_min_ctas(device_index):
        return _KV_GROUP
    return 1


def fp8_mqa_logits_triton(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    clean_logits: bool = True,
) -> torch.Tensor:
    """Triton implementation of DeepGEMM's fp8_mqa_logits.

    Args:
        q:            [M, H, D] fp8_e4m3fn
        kv:           (k_fp8 [N, D], k_scales [N]) — fp8_e4m3fn, float32
        weights:      [M, H] float32
        cu_seqlen_ks: [M] int32
        cu_seqlen_ke: [M] int32
        clean_logits: when False, skip the -inf pre-fill of the output
            (indexer top-k reads only `[ks, ke)` per row). Matches DeepGEMM.

    Returns:
        logits:       [M, N] float32

    """
    return _fp8_mqa_logits_triton_impl(
        q,
        kv,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        _select_prefill_kv_group(q.shape[0], kv[0].shape[0]),
    )


def _fp8_mqa_logits_triton_impl(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    kv_group: int,
) -> torch.Tensor:
    k_fp8, k_scales = kv
    k_scales = k_scales.reshape(-1)

    M, num_heads, head_dim = q.shape
    N = k_fp8.shape[0]

    # The grid covers every (m, n_block) and each tile stores its full row
    # span, so a -inf pre-fill would be entirely overwritten; `clean_logits`
    # is accepted for DeepGEMM signature parity only.
    logits = torch.empty((M, N), dtype=torch.float32, device=q.device)

    BLOCK_H = max(16, triton.next_power_of_2(num_heads))
    BLOCK_D = triton.next_power_of_2(head_dim)

    # Pre-decode FP8 → bf16; the kernel runs a straight `tl.dot`.
    q_bf16 = q.to(torch.bfloat16)
    k_bf16 = k_fp8.to(torch.bfloat16)

    # Grid depends on the autotuned BLOCK_N and the M/N-selected KV_GROUP.
    grid = lambda meta: (  # noqa: E731
        M,
        triton.cdiv(N, meta["BLOCK_N"] * meta["KV_GROUP"]),
    )
    _fp8_mqa_logits_kernel[grid](
        q_bf16,
        k_bf16,
        k_scales,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        logits,
        q_bf16.stride(0),
        q_bf16.stride(1),
        q_bf16.stride(2),
        k_bf16.stride(0),
        k_bf16.stride(1),
        weights.stride(0),
        weights.stride(1),
        logits.stride(0),
        logits.stride(1),
        num_heads=num_heads,
        head_dim=head_dim,
        N=N,
        BLOCK_H=BLOCK_H,
        BLOCK_D=BLOCK_D,
        KV_GROUP=kv_group,
        FACTOR_K_SCALE=os.environ.get("VLLM_INDEXER_LOGITS_FACTOR_K_SCALE", "0") == "1",
    )
    return logits


def warmup_fp8_mqa_logits_triton(
    num_heads: int,
    head_dim: int,
    device: torch.device,
) -> None:
    """Prime the prefill `@triton.autotune` cache so first-call doesn't pay
    the inline sweep (~5–8 s on A100 SM80). KV_GROUP is an M/N-selected
    constexpr, so on SM80 warm both specializations at the small warmup shape:
    the short-N shape runs the tuner sweep, then the forced grouped launch just
    JIT-compiles against the cached best config. Other devices need only the
    ungrouped specialization."""
    _warmup_fp8_mqa_logits_shape(
        num_heads, head_dim, _PREFILL_WARMUP_M, _PREFILL_WARMUP_N, device
    )
    if _IS_SM80:
        _warmup_fp8_mqa_logits_shape(
            num_heads,
            head_dim,
            _PREFILL_WARMUP_M,
            _KV_GROUP_MIN_N,
            device,
            kv_group_override=_KV_GROUP,
        )


def _warmup_fp8_mqa_logits_shape(
    num_heads: int,
    head_dim: int,
    m: int,
    n: int,
    device: torch.device,
    kv_group_override: int | None = None,
) -> None:
    q = torch.empty(m, num_heads, head_dim, dtype=torch.float8_e4m3fn, device=device)
    k = torch.empty(n, head_dim, dtype=torch.float8_e4m3fn, device=device)
    scales = torch.zeros(n, dtype=torch.float32, device=device)
    weights = torch.zeros(m, num_heads, dtype=torch.float32, device=device)
    ks = torch.zeros(m, dtype=torch.int32, device=device)
    ke = torch.full((m,), n, dtype=torch.int32, device=device)
    kv_group = (
        _select_prefill_kv_group(m, n)
        if kv_group_override is None
        else kv_group_override
    )
    _fp8_mqa_logits_triton_impl(q, (k, scales), weights, ks, ke, kv_group)


def warmup_fp8_paged_mqa_logits_triton(
    num_heads: int,
    head_dim: int,
    block_size: int,
    device: torch.device,
) -> None:
    """Prime the paged-decode `@triton.autotune` cache for the indexer's
    logits kernel (see `warmup_fp8_mqa_logits_triton` for rationale).
    """
    num_blocks = 2
    q = torch.empty(1, 1, num_heads, head_dim, dtype=torch.float8_e4m3fn, device=device)
    kv_cache = torch.zeros(
        num_blocks, block_size, 1, head_dim + 4, dtype=torch.uint8, device=device
    )
    weights = torch.zeros(1, num_heads, dtype=torch.float32, device=device)
    context_lens = torch.tensor([[block_size]], dtype=torch.int32, device=device)
    block_tables = torch.zeros(1, 1, dtype=torch.int32, device=device)
    fp8_paged_mqa_logits_triton(
        q, kv_cache, weights, context_lens, block_tables, max_model_len=block_size
    )
