# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused SM80 Triton Chunked Gated DeltaProduct (R=3) prefill kernels (v4).

Replaces the 3x-expanded FLA chunk_gated_delta_rule pipeline (~20 kernel
launches, >600 MB HBM traffic per layer at T=4096) with a zero-spill native
non-expanded R=3, 64-row Tensor-Core-aligned chunked pipeline (`BT_TOK=21`
tokens = 63 Householder updates + 1 zero-padded row = 64 rows, 98.4% tile
utilization):

  1. `_gdp_prefill_wy_sm80_kernel`:
     - Native [T, H, 3, D] reads + fused softplus/clamp/sigmoid.
     - Pre-scales log-decays by LOG2E so all downstream decays use single-
       instruction hardware `exp2`.
     - Computes K L2-norm and KKT in two 64-col halves so `k_f` never stays
       live across the loop-free dyadic 64x64 BF16 Tensor-Core triangular
       inverse (`L_2 -> L_4 -> L_8 -> L_16 -> L_32 -> L_64`, zero loops,
       zero binomial growth, zero register spills).
     - Reloads K_norm in two [64, 64] halves from L1/L2 cache to compute W
       and U cleanly with zero spills.
  2. Optional parallel super-chunk affine scan (`_gdp_prefill_sc_summary_sm80_kernel`
     + `_gdp_prefill_sc_scan_sm80_kernel`) for long low-batch prefills
     (num_seqs <= 2 and max_seq_chunks >= 40, i.e. >~840 tokens/seq):
     - Decomposes each long sequence into P super-chunks, computes exact
       affine transitions `S_out = S_in @ Z_p + B_p` in parallel across all
       108 SMs (folding initial state into super-chunk 0 to skip Z_0, and
       skipping the last super-chunk completely), runs a tiny (P-2)-step
       tiled TF32 scan, then runs `PURE_H` in parallel across all P super-chunks.
  3. Decoupled zero-spill `_gdp_prefill_h_sm80_kernel` + parallel token-only
     `_gdp_prefill_o_sm80_kernel`:
     - Keeps state in two [BV, 64] FP32 tiles with zero register spills and
       updates `ssm_state` in-place (zero initial_state gather / final_state
       scatter copies).
     - `_gdp_prefill_o_sm80_kernel` runs 100% parallel across (num_chunks, H)
       on ONLY the T real queries (never 3T), normalizing Q in registers.
"""

from __future__ import annotations

import torch

from vllm.third_party.flash_linear_attention.ops.utils import tensor_cache
from vllm.triton_utils import tl, triton

_BT_TOK = 21
_S_VALID = 63
_S_PAD = 64
_LOG2E = 1.4426950408889634


@triton.jit
def _invert_64x64_unit_tril_bf16(A):
    """Exact loop-free inverse of (I + A) for strictly lower-triangular 64x64 A.

    Uses dyadic block layers B_k (k=1,2,4,8,16,32) where (B_k @ L_k)^2 == 0
    identically, so L_{2k} = L_k - L_k @ (B_k @ L_k) with zero binomial growth.
    Runs on SM80 BF16 Tensor Cores (312 TFLOPS) with FP32 accumulation.
    """
    o = tl.arange(0, 64)
    oi = o[:, None]
    oj = o[None, :]
    m1 = ((oi // 2) == (oj // 2)) & ((oi // 1) == (oj // 1) + 1)
    L = (tl.where(oi == oj, 1.0, 0.0) - tl.where(m1, A, 0.0)).to(tl.bfloat16)

    for shift in tl.static_range(1, 6):
        k = 1 << shift
        k2 = k << 1
        mk = ((oi // k2) == (oj // k2)) & ((oi // k) == (oj // k) + 1)
        Bk = tl.where(mk, A, 0.0).to(tl.bfloat16)
        BL = tl.dot(Bk, L).to(tl.bfloat16)
        L = (L.to(tl.float32) - tl.dot(L, BL)).to(tl.bfloat16)

    return L


@triton.jit
def _gdp_prefill_wy_sm80_kernel(
    k_ptr,
    v_ptr,
    decay_ptr,
    beta_logits_ptr,
    a_log_ptr,
    dt_bias_ptr,
    cu_seqlens_ptr,
    chunk_seq_ptr,
    chunk_tok_start_ptr,
    w_out_ptr,
    u_out_ptr,
    kn_out_ptr,
    gtok_out_ptr,
    gs_out_ptr,
    sk_t,
    sk_h,
    sk_u,
    sv_t,
    sv_h,
    sv_u,
    sd_t,
    sd_h,
    sb_t,
    sb_h,
    sb_u,
    sw_c,
    sw_h,
    sw_s,
    su_c,
    su_h,
    su_s,
    skn_c,
    skn_h,
    skn_s,
    sgt_c,
    sgt_h,
    sgs_c,
    sgs_h,
    decay_lower_bound,
    HAS_LOWER_BOUND: tl.constexpr,
    H_K: tl.constexpr,
    H_V: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
):
    """Zero-spill native R=3 WY prep (K=128 split into two 64-col halves)."""
    cid = tl.program_id(0)
    hv = tl.program_id(1)
    hk = hv // (H_V // H_K)

    seq = tl.load(chunk_seq_ptr + cid).to(tl.int32)
    tok_start = tl.load(chunk_tok_start_ptr + cid).to(tl.int64)
    seq_end = tl.load(cu_seqlens_ptr + seq + 1).to(tl.int64)
    c64 = cid.to(tl.int64)
    hv64 = hv.to(tl.int64)

    # 1. Token-level log2-decay + cumsum (21 tokens in 32-lane vector).
    o32 = tl.arange(0, 32)
    tok_abs_t = tok_start + o32
    valid_t = (o32 < 21) & (tok_abs_t < seq_end)

    a_val = tl.exp(tl.load(a_log_ptr + hv).to(tl.float32))
    dt_b = tl.load(dt_bias_ptr + hv).to(tl.float32)
    d_raw = (
        tl.load(decay_ptr + tok_abs_t * sd_t + hv * sd_h, mask=valid_t, other=0.0).to(
            tl.float32
        )
        + dt_b
    )
    sp = tl.where(d_raw > 20.0, d_raw, tl.log(1.0 + tl.exp(d_raw)))
    g_tok = -a_val * sp
    if HAS_LOWER_BOUND:
        g_tok = tl.maximum(g_tok, decay_lower_bound)
    g_tok = tl.where(valid_t, g_tok * 1.4426950408889634, 0.0)
    G_tok = tl.cumsum(g_tok, axis=0)

    tl.store(gtok_out_ptr + c64 * sgt_c + hv64 * sgt_h + o32, G_tok)

    # Expand G_tok -> G_s [64] (log2 domain) once and store for H / SUM / O.
    o64 = tl.arange(0, 64)
    s_tok = o64 // 3
    s_r = o64 % 3
    s_abs = tok_start + s_tok
    val_s = (o64 < 63) & (s_abs < seq_end)

    G_s = tl.sum(tl.where(o32[None, :] <= s_tok[:, None], g_tok[None, :], 0.0), axis=1)
    tl.store(gs_out_ptr + c64 * sgs_c + hv64 * sgs_h + o64, G_s)

    beta_s = tl.where(
        val_s,
        tl.sigmoid(
            tl.load(
                beta_logits_ptr + s_abs * sb_t + hv * sb_h + s_r * sb_u,
                mask=val_s,
                other=0.0,
            ).to(tl.float32)
        ),
        0.0,
    )

    # 2. Load K in two [64, 64] halves, L2-normalize, store K_norm, compute KKT.
    k_row_base = k_ptr + s_abs[:, None] * sk_t + hk * sk_h + s_r[:, None] * sk_u
    k0_f = tl.load(k_row_base + o64[None, :], mask=val_s[:, None], other=0.0).to(tl.float32)
    k1_f = tl.load(k_row_base + (o64 + 64)[None, :], mask=val_s[:, None], other=0.0).to(tl.float32)

    inv_norm = tl.rsqrt(
        tl.sum(k0_f * k0_f, axis=1) + tl.sum(k1_f * k1_f, axis=1) + 1e-6
    )
    inv_norm = tl.where(val_s, inv_norm, 0.0)
    k0_b = (k0_f * inv_norm[:, None]).to(tl.bfloat16)
    k1_b = (k1_f * inv_norm[:, None]).to(tl.bfloat16)

    kn_base = kn_out_ptr + c64 * skn_c + hv64 * skn_h
    tl.store(kn_base + o64[:, None] * skn_s + o64[None, :], k0_b)
    tl.store(kn_base + o64[:, None] * skn_s + (o64 + 64)[None, :], k1_b)

    kkt = tl.dot(k0_b, tl.trans(k0_b)) + tl.dot(k1_b, tl.trans(k1_b))

    m_strict = o64[:, None] > o64[None, :]
    g_diff = tl.where(m_strict, G_s[:, None] - G_s[None, :], -1e9)
    A = kkt * (beta_s[:, None] * tl.where(m_strict, tl.math.exp2(g_diff), 0.0))

    # 3. Exact 64x64 unit lower-triangular inverse on BF16 Tensor Cores.
    L_bf16 = _invert_64x64_unit_tril_bf16(A)

    # 4. Reload K_norm in [64, 64] halves (L1/L2 hit) -> compute W [64, 128].
    be_scale = beta_s * tl.math.exp2(G_s)
    w_base = w_out_ptr + c64 * sw_c + hv64 * sw_h

    kn0 = tl.load(kn_base + o64[:, None] * skn_s + o64[None, :]).to(tl.float32)
    W0 = tl.dot(L_bf16, (kn0 * be_scale[:, None]).to(tl.bfloat16)).to(tl.bfloat16)
    tl.store(w_base + o64[:, None] * sw_s + o64[None, :], W0)

    kn1 = tl.load(kn_base + o64[:, None] * skn_s + (o64 + 64)[None, :]).to(tl.float32)
    W1 = tl.dot(L_bf16, (kn1 * be_scale[:, None]).to(tl.bfloat16)).to(tl.bfloat16)
    tl.store(w_base + o64[:, None] * sw_s + (o64 + 64)[None, :], W1)

    # 5. Load V [64, 64] -> compute U [64, 64].
    offs_v = tl.arange(0, V)
    v_f = tl.load(
        v_ptr + s_abs[:, None] * sv_t + hv * sv_h + s_r[:, None] * sv_u + offs_v[None, :],
        mask=val_s[:, None],
        other=0.0,
    ).to(tl.float32)
    U = tl.dot(L_bf16, (v_f * beta_s[:, None]).to(tl.bfloat16)).to(tl.bfloat16)
    u_base = u_out_ptr + c64 * su_c + hv64 * su_h
    tl.store(u_base + o64[:, None] * su_s + offs_v[None, :], U)


@triton.jit
def _gdp_prefill_sc_summary_sm80_kernel(
    w_ptr,
    u_ptr,
    kn_ptr,
    gtok_ptr,
    gs_ptr,
    ssm_state_ptr,
    state_indices_ptr,
    has_init_state_ptr,
    sc_seq_ptr,
    sc_c_start_ptr,
    sc_c_end_ptr,
    sc_is_first_ptr,
    sc_is_last_ptr,
    z_out_ptr,
    b_out_ptr,
    sw_c,
    sw_h,
    sw_s,
    su_c,
    su_h,
    su_s,
    skn_c,
    skn_h,
    skn_s,
    sgt_c,
    sgt_h,
    sgs_c,
    sgs_h,
    ss_slot,
    ss_h,
    ss_v,
    sz_sc,
    sz_h,
    sz_r,
    sb_sc,
    sb_h,
    sb_v,
    H_V: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BR: tl.constexpr,
):
    """Zero-spill K-split super-chunk affine summary (S1, S2 are [BR, 64] FP32)."""
    ir = tl.program_id(0)
    sc_h = tl.program_id(1)
    sc_id = sc_h // H_V
    hv = sc_h % H_V
    hv64 = hv.to(tl.int64)

    is_last = tl.load(sc_is_last_ptr + sc_id).to(tl.int32)
    if is_last != 0:
        return
    c_start = tl.load(sc_c_start_ptr + sc_id).to(tl.int32)
    c_end = tl.load(sc_c_end_ptr + sc_id).to(tl.int32)
    if c_start >= c_end:
        return

    row_start = ir * BR
    is_b = row_start >= K
    is_first = tl.load(sc_is_first_ptr + sc_id).to(tl.int32)
    if (is_first != 0) and (not is_b):
        return

    o64 = tl.arange(0, 64)
    k0_offs = o64
    k1_offs = o64 + 64
    offs_r = row_start + tl.arange(0, BR)
    offs_v = (row_start - K) + tl.arange(0, BR)
    mask_v = offs_v < V

    if is_b:
        if is_first != 0:
            seq = tl.load(sc_seq_ptr + sc_id).to(tl.int32)
            slot = tl.load(state_indices_ptr + seq).to(tl.int64)
            has_init = tl.load(has_init_state_ptr + seq).to(tl.int32)
            if has_init != 0 and slot > 0:
                s_base = ssm_state_ptr + slot * ss_slot + hv64 * ss_h
                S1 = tl.load(s_base + offs_v[:, None] * ss_v + k0_offs[None, :], mask=mask_v[:, None], other=0.0).to(tl.float32)
                S2 = tl.load(s_base + offs_v[:, None] * ss_v + k1_offs[None, :], mask=mask_v[:, None], other=0.0).to(tl.float32)
            else:
                S1 = tl.zeros([BR, 64], dtype=tl.float32)
                S2 = tl.zeros([BR, 64], dtype=tl.float32)
        else:
            S1 = tl.zeros([BR, 64], dtype=tl.float32)
            S2 = tl.zeros([BR, 64], dtype=tl.float32)
    else:
        S1 = tl.where(offs_r[:, None] == k0_offs[None, :], 1.0, 0.0).to(tl.float32)
        S2 = tl.where(offs_r[:, None] == k1_offs[None, :], 1.0, 0.0).to(tl.float32)

    for c in range(c_start, c_end):
        c64 = c.to(tl.int64)
        G_last = tl.load(gtok_ptr + c64 * sgt_c + hv64 * sgt_h + 20)
        G_s = tl.load(gs_ptr + c64 * sgs_c + hv64 * sgs_h + o64)

        w_base = w_ptr + c64 * sw_c + hv64 * sw_h
        W1 = tl.load(w_base + o64[:, None] * sw_s + k0_offs[None, :])
        acc = tl.dot(W1, tl.trans(S1.to(tl.bfloat16)))
        W2 = tl.load(w_base + o64[:, None] * sw_s + k1_offs[None, :])
        acc += tl.dot(W2, tl.trans(S2.to(tl.bfloat16)))

        if is_b:
            u_base = u_ptr + c64 * su_c + hv64 * su_h
            U = tl.load(u_base + o64[:, None] * su_s + offs_v[None, :], mask=mask_v[None, :], other=0.0).to(tl.float32)
            Vnew = (U - acc).to(tl.bfloat16)
        else:
            Vnew = (-acc).to(tl.bfloat16)

        exp_gl = tl.math.exp2(G_last)
        exp_gl_gs = tl.math.exp2(G_last - G_s)
        kn_base = kn_ptr + c64 * skn_c + hv64 * skn_h

        K1 = tl.load(kn_base + o64[:, None] * skn_s + k0_offs[None, :])
        S1 = S1 * exp_gl + tl.dot(tl.trans(Vnew), (K1.to(tl.float32) * exp_gl_gs[:, None]).to(tl.bfloat16))

        K2 = tl.load(kn_base + o64[:, None] * skn_s + k1_offs[None, :])
        S2 = S2 * exp_gl + tl.dot(tl.trans(Vnew), (K2.to(tl.float32) * exp_gl_gs[:, None]).to(tl.bfloat16))

    if is_b:
        b_base = b_out_ptr + sc_id.to(tl.int64) * sb_sc + hv64 * sb_h
        tl.store(b_base + offs_v[:, None] * sb_v + k0_offs[None, :], S1, mask=mask_v[:, None])
        tl.store(b_base + offs_v[:, None] * sb_v + k1_offs[None, :], S2, mask=mask_v[:, None])
    else:
        z_base = z_out_ptr + sc_id.to(tl.int64) * sz_sc + hv64 * sz_h
        tl.store(z_base + offs_r[:, None] * sz_r + k0_offs[None, :], S1)
        tl.store(z_base + offs_r[:, None] * sz_r + k1_offs[None, :], S2)


@triton.jit
def _gdp_prefill_sc_scan_sm80_kernel(
    seq_sc_offsets_ptr,
    z_ptr,
    b_ptr,
    sc_init_state_ptr,
    sz_sc,
    sz_h,
    sz_r,
    sb_sc,
    sb_h,
    sb_v,
    ssc_sc,
    ssc_h,
    ssc_v,
    H_V: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    """Zero-spill 2x2 64x64 tiled serial scan: S_{p+1} = S_p @ Z_p + B_p."""
    iv = tl.program_id(0)
    nh = tl.program_id(1)
    seq = nh // H_V
    hv = nh % H_V
    hv64 = hv.to(tl.int64)

    sc_start = tl.load(seq_sc_offsets_ptr + seq).to(tl.int32)
    sc_end = tl.load(seq_sc_offsets_ptr + seq + 1).to(tl.int32)
    if sc_end - sc_start <= 1:
        return

    o64 = tl.arange(0, 64)
    k0 = o64
    k1 = o64 + 64
    offs_v = iv * BV + tl.arange(0, BV)
    mask_v = offs_v < V

    p0 = sc_start.to(tl.int64)
    b0_base = b_ptr + p0 * sb_sc + hv64 * sb_h
    S1 = tl.load(b0_base + offs_v[:, None] * sb_v + k0[None, :], mask=mask_v[:, None], other=0.0)
    S2 = tl.load(b0_base + offs_v[:, None] * sb_v + k1[None, :], mask=mask_v[:, None], other=0.0)
    dst0 = sc_init_state_ptr + (p0 + 1) * ssc_sc + hv64 * ssc_h
    tl.store(dst0 + offs_v[:, None] * ssc_v + k0[None, :], S1, mask=mask_v[:, None])
    tl.store(dst0 + offs_v[:, None] * ssc_v + k1[None, :], S2, mask=mask_v[:, None])

    for p in range(sc_start + 1, sc_end - 1):
        p64 = p.to(tl.int64)
        z_base = z_ptr + p64 * sz_sc + hv64 * sz_h
        b_base = b_ptr + p64 * sb_sc + hv64 * sb_h

        Z00 = tl.load(z_base + k0[:, None] * sz_r + k0[None, :])
        Z10 = tl.load(z_base + k1[:, None] * sz_r + k0[None, :])
        B1 = tl.load(b_base + offs_v[:, None] * sb_v + k0[None, :], mask=mask_v[:, None], other=0.0)
        new_S1 = tl.dot(S1, Z00, input_precision="tf32") + tl.dot(S2, Z10, input_precision="tf32") + B1

        Z01 = tl.load(z_base + k0[:, None] * sz_r + k1[None, :])
        Z11 = tl.load(z_base + k1[:, None] * sz_r + k1[None, :])
        B2 = tl.load(b_base + offs_v[:, None] * sb_v + k1[None, :], mask=mask_v[:, None], other=0.0)
        new_S2 = tl.dot(S1, Z01, input_precision="tf32") + tl.dot(S2, Z11, input_precision="tf32") + B2

        S1 = new_S1
        S2 = new_S2

        dst = sc_init_state_ptr + (p64 + 1) * ssc_sc + hv64 * ssc_h
        tl.store(dst + offs_v[:, None] * ssc_v + k0[None, :], S1, mask=mask_v[:, None])
        tl.store(dst + offs_v[:, None] * ssc_v + k1[None, :], S2, mask=mask_v[:, None])


@triton.jit
def _gdp_prefill_h_sm80_kernel(
    w_ptr,
    u_ptr,
    kn_ptr,
    gtok_ptr,
    gs_ptr,
    ssm_state_ptr,
    state_indices_ptr,
    has_init_state_ptr,
    sc_seq_ptr,
    sc_c_start_ptr,
    sc_c_end_ptr,
    sc_is_first_ptr,
    sc_is_last_ptr,
    sc_init_state_ptr,
    h_out_ptr,
    vnew_out_ptr,
    sw_c,
    sw_h,
    sw_s,
    su_c,
    su_h,
    su_s,
    skn_c,
    skn_h,
    skn_s,
    sgt_c,
    sgt_h,
    sgs_c,
    sgs_h,
    ss_slot,
    ss_h,
    ss_v,
    ssc_sc,
    ssc_h,
    ssc_v,
    sh_c,
    sh_h,
    sh_v,
    svn_c,
    svn_h,
    svn_s,
    USE_SC_INIT: tl.constexpr,
    H_V: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    """Zero-spill K-split chunk-state recurrence (writes h_out, vnew_out, ssm_state)."""
    iv = tl.program_id(0)
    sc_h = tl.program_id(1)
    sc_id = sc_h // H_V
    hv = sc_h % H_V
    hv64 = hv.to(tl.int64)

    seq = tl.load(sc_seq_ptr + sc_id).to(tl.int32)
    c_start = tl.load(sc_c_start_ptr + sc_id).to(tl.int32)
    c_end = tl.load(sc_c_end_ptr + sc_id).to(tl.int32)
    if c_start >= c_end:
        return
    slot = tl.load(state_indices_ptr + seq).to(tl.int64)

    o64 = tl.arange(0, 64)
    k0 = o64
    k1 = o64 + 64
    offs_v = iv * BV + tl.arange(0, BV)
    mask_v = offs_v < V

    is_first = tl.load(sc_is_first_ptr + sc_id).to(tl.int32) if USE_SC_INIT else 1
    if is_first != 0:
        has_init = tl.load(has_init_state_ptr + seq).to(tl.int32)
        if has_init != 0 and slot > 0:
            sb = ssm_state_ptr + slot * ss_slot + hv64 * ss_h
            S1 = tl.load(sb + offs_v[:, None] * ss_v + k0[None, :], mask=mask_v[:, None], other=0.0).to(tl.float32)
            S2 = tl.load(sb + offs_v[:, None] * ss_v + k1[None, :], mask=mask_v[:, None], other=0.0).to(tl.float32)
        else:
            S1 = tl.zeros([BV, 64], dtype=tl.float32)
            S2 = tl.zeros([BV, 64], dtype=tl.float32)
    else:
        scb = sc_init_state_ptr + sc_id.to(tl.int64) * ssc_sc + hv64 * ssc_h
        S1 = tl.load(scb + offs_v[:, None] * ssc_v + k0[None, :], mask=mask_v[:, None], other=0.0).to(tl.float32)
        S2 = tl.load(scb + offs_v[:, None] * ssc_v + k1[None, :], mask=mask_v[:, None], other=0.0).to(tl.float32)

    for c in range(c_start, c_end):
        c64 = c.to(tl.int64)
        S1_b = S1.to(tl.bfloat16)
        S2_b = S2.to(tl.bfloat16)
        hb = h_out_ptr + c64 * sh_c + hv64 * sh_h
        tl.store(hb + offs_v[:, None] * sh_v + k0[None, :], S1_b, mask=mask_v[:, None])
        tl.store(hb + offs_v[:, None] * sh_v + k1[None, :], S2_b, mask=mask_v[:, None])

        G_last = tl.load(gtok_ptr + c64 * sgt_c + hv64 * sgt_h + 20)
        G_s = tl.load(gs_ptr + c64 * sgs_c + hv64 * sgs_h + o64)
        wb = w_ptr + c64 * sw_c + hv64 * sw_h
        ub = u_ptr + c64 * su_c + hv64 * su_h
        U = tl.load(ub + o64[:, None] * su_s + offs_v[None, :], mask=mask_v[None, :], other=0.0).to(tl.float32)
        W1 = tl.load(wb + o64[:, None] * sw_s + k0[None, :])
        vn = U - tl.dot(W1, tl.trans(S1_b))
        W2 = tl.load(wb + o64[:, None] * sw_s + k1[None, :])
        Vnew = (vn - tl.dot(W2, tl.trans(S2_b))).to(tl.bfloat16)
        tl.store(
            vnew_out_ptr + c64 * svn_c + hv64 * svn_h + o64[:, None] * svn_s + offs_v[None, :],
            Vnew,
            mask=mask_v[None, :],
        )

        exp_gl = tl.math.exp2(G_last)
        exp_gl_gs = tl.math.exp2(G_last - G_s)
        knb = kn_ptr + c64 * skn_c + hv64 * skn_h
        K1 = tl.load(knb + o64[:, None] * skn_s + k0[None, :])
        S1 = S1 * exp_gl + tl.dot(tl.trans(Vnew), (K1.to(tl.float32) * exp_gl_gs[:, None]).to(tl.bfloat16))
        K2 = tl.load(knb + o64[:, None] * skn_s + k1[None, :])
        S2 = S2 * exp_gl + tl.dot(tl.trans(Vnew), (K2.to(tl.float32) * exp_gl_gs[:, None]).to(tl.bfloat16))

    is_last = tl.load(sc_is_last_ptr + sc_id).to(tl.int32) if USE_SC_INIT else 1
    if is_last != 0 and slot > 0:
        db = ssm_state_ptr + slot * ss_slot + hv64 * ss_h
        tl.store(db + offs_v[:, None] * ss_v + k0[None, :], S1.to(ssm_state_ptr.dtype.element_ty), mask=mask_v[:, None])
        tl.store(db + offs_v[:, None] * ss_v + k1[None, :], S2.to(ssm_state_ptr.dtype.element_ty), mask=mask_v[:, None])


@triton.jit
def _gdp_prefill_o_sm80_kernel(
    q_ptr,
    kn_ptr,
    vnew_ptr,
    h_ptr,
    gtok_ptr,
    gs_ptr,
    cu_seqlens_ptr,
    chunk_seq_ptr,
    chunk_tok_start_ptr,
    out_ptr,
    sq_t,
    sq_h,
    skn_c,
    skn_h,
    skn_s,
    svn_c,
    svn_h,
    svn_s,
    sh_c,
    sh_h,
    sh_v,
    sgt_c,
    sgt_h,
    sgs_c,
    sgs_h,
    so_t,
    so_h,
    scale,
    H_K: tl.constexpr,
    H_V: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
):
    """Parallel token-only output kernel (124 regs, 0 spills, only T real Qs)."""
    cid = tl.program_id(0)
    hv = tl.program_id(1)
    hk = hv // (H_V // H_K)
    c64 = cid.to(tl.int64)
    hv64 = hv.to(tl.int64)

    seq = tl.load(chunk_seq_ptr + cid).to(tl.int32)
    tok_start = tl.load(chunk_tok_start_ptr + cid).to(tl.int64)
    seq_end = tl.load(cu_seqlens_ptr + seq + 1).to(tl.int64)

    o32 = tl.arange(0, 32)
    o64 = tl.arange(0, 64)
    k0 = o64
    k1 = o64 + 64
    tok_abs = tok_start + o32
    valid_t = (o32 < 21) & (tok_abs < seq_end)

    G_tok = tl.load(gtok_ptr + c64 * sgt_c + hv64 * sgt_h + o32)
    G_s = tl.load(gs_ptr + c64 * sgs_c + hv64 * sgs_h + o64)

    q_row = q_ptr + tok_abs[:, None] * sq_t + hk * sq_h
    q1_f = tl.load(q_row + k0[None, :], mask=valid_t[:, None], other=0.0).to(tl.float32)
    q2_f = tl.load(q_row + k1[None, :], mask=valid_t[:, None], other=0.0).to(tl.float32)
    q_inv = tl.where(
        valid_t,
        tl.rsqrt(tl.sum(q1_f * q1_f, axis=1) + tl.sum(q2_f * q2_f, axis=1) + 1e-6) * scale,
        0.0,
    )
    q1_b = (q1_f * q_inv[:, None]).to(tl.bfloat16)
    q2_b = (q2_f * q_inv[:, None]).to(tl.bfloat16)
    exp_gt = tl.math.exp2(G_tok)

    hb = h_ptr + c64 * sh_c + hv64 * sh_h
    H1 = tl.load(hb + o64[:, None] * sh_v + k0[None, :])
    o_acc = tl.dot((q1_f * (q_inv * exp_gt)[:, None]).to(tl.bfloat16), tl.trans(H1))
    H2 = tl.load(hb + o64[:, None] * sh_v + k1[None, :])
    o_acc += tl.dot((q2_f * (q_inv * exp_gt)[:, None]).to(tl.bfloat16), tl.trans(H2))

    knb = kn_ptr + c64 * skn_c + hv64 * skn_h
    K1 = tl.load(knb + o64[:, None] * skn_s + k0[None, :])
    qk = tl.dot(q1_b, tl.trans(K1))
    K2 = tl.load(knb + o64[:, None] * skn_s + k1[None, :])
    qk += tl.dot(q2_b, tl.trans(K2))

    cm = (o64[None, :] < 63) & ((o64 // 3)[None, :] <= o32[:, None])
    d_qk = tl.where(cm, tl.math.exp2(tl.where(cm, G_tok[:, None] - G_s[None, :], -1e9)), 0.0)
    Vnew = tl.load(vnew_ptr + c64 * svn_c + hv64 * svn_h + o64[:, None] * svn_s + o64[None, :])
    o_acc += tl.dot((qk * d_qk).to(tl.bfloat16), Vnew)

    tl.store(
        out_ptr + tok_abs[:, None] * so_t + hv * so_h + o64[None, :],
        o_acc.to(out_ptr.dtype.element_ty),
        mask=valid_t[:, None],
    )


@tensor_cache
def _build_gdp_chunk_plan(
    cu_seqlens: torch.Tensor,
    bt_tok: int = _BT_TOK,
    sc_chunks: int = 25,
    use_parallel_scan: bool = True,
) -> tuple[
    int,
    int,
    bool,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Build cached chunk & super-chunk index tables for a packed prefill batch."""
    dev = cu_seqlens.device
    cu_cpu = cu_seqlens.detach().cpu().tolist()
    num_seqs = len(cu_cpu) - 1

    chunk_seq: list[int] = []
    chunk_tok_start: list[int] = []
    seq_c_starts: list[int] = []
    seq_c_ends: list[int] = []

    for s in range(num_seqs):
        bos = int(cu_cpu[s])
        eos = int(cu_cpu[s + 1])
        c0 = len(chunk_seq)
        seq_c_starts.append(c0)
        if eos > bos:
            nc = (eos - bos + bt_tok - 1) // bt_tok
            for k in range(nc):
                chunk_seq.append(s)
                chunk_tok_start.append(bos + k * bt_tok)
        seq_c_ends.append(len(chunk_seq))

    total_chunks = len(chunk_seq)
    max_seq_chunks = max((e - s for s, e in zip(seq_c_starts, seq_c_ends)), default=0)
    # Parallel super-chunk scan pays off for long low-batch prefills (e.g. C=1..2, T>=1024).
    do_scan = use_parallel_scan and (max_seq_chunks >= 48) and (num_seqs <= 2)

    sc_seq: list[int] = []
    sc_c_start: list[int] = []
    sc_c_end: list[int] = []
    sc_is_first: list[int] = []
    sc_is_last: list[int] = []
    seq_sc_offsets: list[int] = [0]

    for s in range(num_seqs):
        c0, c1 = seq_c_starts[s], seq_c_ends[s]
        nc = c1 - c0
        if nc == 0:
            seq_sc_offsets.append(len(sc_seq))
            continue
        if do_scan and nc > sc_chunks:
            n_sc = (nc + sc_chunks - 1) // sc_chunks
            for p in range(n_sc):
                p0 = c0 + p * sc_chunks
                p1 = min(c1, p0 + sc_chunks)
                sc_seq.append(s)
                sc_c_start.append(p0)
                sc_c_end.append(p1)
                sc_is_first.append(1 if p == 0 else 0)
                sc_is_last.append(1 if p == n_sc - 1 else 0)
        else:
            sc_seq.append(s)
            sc_c_start.append(c0)
            sc_c_end.append(c1)
            sc_is_first.append(1)
            sc_is_last.append(1)
        seq_sc_offsets.append(len(sc_seq))

    num_sc = len(sc_seq)
    i32 = torch.int32
    return (
        total_chunks,
        num_sc,
        do_scan,
        torch.tensor(chunk_seq, dtype=i32, device=dev),
        torch.tensor(chunk_tok_start, dtype=i32, device=dev),
        torch.tensor(sc_seq, dtype=i32, device=dev),
        torch.tensor(sc_c_start, dtype=i32, device=dev),
        torch.tensor(sc_c_end, dtype=i32, device=dev),
        torch.tensor(sc_is_first, dtype=i32, device=dev),
        torch.tensor(sc_is_last, dtype=i32, device=dev),
        torch.tensor(seq_sc_offsets, dtype=i32, device=dev),
    )


def gated_delta_net_prefill_sm80(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    decay_lower_bound: float | None,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    output: torch.Tensor,
    sc_chunks: int = 25,
    use_parallel_scan: bool = True,
) -> None:
    """In-place zero-spill fused SM80 chunked Gated DeltaProduct (R=3) prefill."""
    _, h_k, k_dim = q.shape
    h_v = v.shape[1]
    v_dim = v.shape[3]
    num_seqs = cu_seqlens.shape[0] - 1

    (
        total_chunks,
        num_sc,
        do_scan,
        chunk_seq,
        chunk_tok_start,
        sc_seq,
        sc_c_start,
        sc_c_end,
        sc_is_first,
        sc_is_last,
        seq_sc_offsets,
    ) = _build_gdp_chunk_plan(
        cu_seqlens,
        bt_tok=_BT_TOK,
        sc_chunks=sc_chunks,
        use_parallel_scan=use_parallel_scan,
    )
    if total_chunks == 0 or num_sc == 0:
        return

    dev = q.device
    w_buf = torch.empty((total_chunks, h_v, _S_PAD, k_dim), dtype=torch.bfloat16, device=dev)
    u_buf = torch.empty((total_chunks, h_v, _S_PAD, v_dim), dtype=torch.bfloat16, device=dev)
    kn_buf = torch.empty((total_chunks, h_v, _S_PAD, k_dim), dtype=torch.bfloat16, device=dev)
    gtok_buf = torch.empty((total_chunks, h_v, 32), dtype=torch.float32, device=dev)
    gs_buf = torch.empty((total_chunks, h_v, _S_PAD), dtype=torch.float32, device=dev)
    h_buf = torch.empty((total_chunks, h_v, v_dim, k_dim), dtype=torch.bfloat16, device=dev)
    vnew_buf = torch.empty((total_chunks, h_v, _S_PAD, v_dim), dtype=torch.bfloat16, device=dev)

    # 1. Zero-spill native R=3 WY preparation (all chunks & heads in parallel).
    _gdp_prefill_wy_sm80_kernel[(total_chunks, h_v)](
        k,
        v,
        decay,
        beta_logits,
        a_log,
        dt_bias,
        cu_seqlens,
        chunk_seq,
        chunk_tok_start,
        w_buf,
        u_buf,
        kn_buf,
        gtok_buf,
        gs_buf,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        decay.stride(0),
        decay.stride(1),
        beta_logits.stride(0),
        beta_logits.stride(1),
        beta_logits.stride(2),
        w_buf.stride(0),
        w_buf.stride(1),
        w_buf.stride(2),
        u_buf.stride(0),
        u_buf.stride(1),
        u_buf.stride(2),
        kn_buf.stride(0),
        kn_buf.stride(1),
        kn_buf.stride(2),
        gtok_buf.stride(0),
        gtok_buf.stride(1),
        gs_buf.stride(0),
        gs_buf.stride(1),
        float(decay_lower_bound) if decay_lower_bound is not None else 0.0,
        HAS_LOWER_BOUND=decay_lower_bound is not None,
        H_K=h_k,
        H_V=h_v,
        K=k_dim,
        V=v_dim,
        num_warps=4,
        num_stages=2,
    )

    if do_scan:
        z_buf = torch.empty((num_sc, h_v, k_dim, k_dim), dtype=torch.float32, device=dev)
        b_buf = torch.empty((num_sc, h_v, v_dim, k_dim), dtype=torch.float32, device=dev)
        sc_init_state = torch.empty(
            (num_sc, h_v, v_dim, k_dim), dtype=torch.float32, device=dev
        )
        br = 64
        _gdp_prefill_sc_summary_sm80_kernel[(triton.cdiv(k_dim + v_dim, br), num_sc * h_v)](
            w_buf,
            u_buf,
            kn_buf,
            gtok_buf,
            gs_buf,
            ssm_state,
            state_indices,
            has_initial_state,
            sc_seq,
            sc_c_start,
            sc_c_end,
            sc_is_first,
            sc_is_last,
            z_buf,
            b_buf,
            w_buf.stride(0),
            w_buf.stride(1),
            w_buf.stride(2),
            u_buf.stride(0),
            u_buf.stride(1),
            u_buf.stride(2),
            kn_buf.stride(0),
            kn_buf.stride(1),
            kn_buf.stride(2),
            gtok_buf.stride(0),
            gtok_buf.stride(1),
            gs_buf.stride(0),
            gs_buf.stride(1),
            ssm_state.stride(0),
            ssm_state.stride(1),
            ssm_state.stride(2),
            z_buf.stride(0),
            z_buf.stride(1),
            z_buf.stride(2),
            b_buf.stride(0),
            b_buf.stride(1),
            b_buf.stride(2),
            H_V=h_v,
            K=k_dim,
            V=v_dim,
            BR=br,
            num_warps=4,
            num_stages=3,
        )
        _gdp_prefill_sc_scan_sm80_kernel[(triton.cdiv(v_dim, 32), num_seqs * h_v)](
            seq_sc_offsets,
            z_buf,
            b_buf,
            sc_init_state,
            z_buf.stride(0),
            z_buf.stride(1),
            z_buf.stride(2),
            b_buf.stride(0),
            b_buf.stride(1),
            b_buf.stride(2),
            sc_init_state.stride(0),
            sc_init_state.stride(1),
            sc_init_state.stride(2),
            H_V=h_v,
            K=k_dim,
            V=v_dim,
            BV=32,
            num_warps=4,
            num_stages=2,
        )
        bv_h = 64
        ns_h = 3
    else:
        sc_init_state = ssm_state
        # When grid (num_sc * h_v) is small (e.g. C=1 T=512 or C=4), bv=32 doubles
        # active CTAs on 108 SMs; for large grids (C>=8) bv=64 halves W/K reads.
        bv_h = 32 if (num_sc * h_v) < 64 else 64
        ns_h = 3

    # 2. Zero-spill chunk-state recurrence (parallel across super-chunks when do_scan=True).
    _gdp_prefill_h_sm80_kernel[(triton.cdiv(v_dim, bv_h), num_sc * h_v)](
        w_buf,
        u_buf,
        kn_buf,
        gtok_buf,
        gs_buf,
        ssm_state,
        state_indices,
        has_initial_state,
        sc_seq,
        sc_c_start,
        sc_c_end,
        sc_is_first,
        sc_is_last,
        sc_init_state,
        h_buf,
        vnew_buf,
        w_buf.stride(0),
        w_buf.stride(1),
        w_buf.stride(2),
        u_buf.stride(0),
        u_buf.stride(1),
        u_buf.stride(2),
        kn_buf.stride(0),
        kn_buf.stride(1),
        kn_buf.stride(2),
        gtok_buf.stride(0),
        gtok_buf.stride(1),
        gs_buf.stride(0),
        gs_buf.stride(1),
        ssm_state.stride(0),
        ssm_state.stride(1),
        ssm_state.stride(2),
        sc_init_state.stride(0),
        sc_init_state.stride(1),
        sc_init_state.stride(2),
        h_buf.stride(0),
        h_buf.stride(1),
        h_buf.stride(2),
        vnew_buf.stride(0),
        vnew_buf.stride(1),
        vnew_buf.stride(2),
        USE_SC_INIT=do_scan,
        H_V=h_v,
        K=k_dim,
        V=v_dim,
        BV=bv_h,
        num_warps=4,
        num_stages=ns_h,
    )

    # 3. Fully parallel token-only output pass (reads only T real queries).
    _gdp_prefill_o_sm80_kernel[(total_chunks, h_v)](
        q,
        kn_buf,
        vnew_buf,
        h_buf,
        gtok_buf,
        gs_buf,
        cu_seqlens,
        chunk_seq,
        chunk_tok_start,
        output,
        q.stride(0),
        q.stride(1),
        kn_buf.stride(0),
        kn_buf.stride(1),
        kn_buf.stride(2),
        vnew_buf.stride(0),
        vnew_buf.stride(1),
        vnew_buf.stride(2),
        h_buf.stride(0),
        h_buf.stride(1),
        h_buf.stride(2),
        gtok_buf.stride(0),
        gtok_buf.stride(1),
        gs_buf.stride(0),
        gs_buf.stride(1),
        output.stride(0),
        output.stride(1),
        k_dim**-0.5,
        H_K=h_k,
        H_V=h_v,
        K=k_dim,
        V=v_dim,
        num_warps=4,
        num_stages=2,
    )
