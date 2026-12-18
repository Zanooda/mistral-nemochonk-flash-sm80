# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM80 online W8A16 (INT8 symmetric group_size=128) Marlin quantization for
large unquantized BF16 dense projections and ParallelLMHead in NemoChonk-Flash.

On Ampere (SM80) CMP 170HX, memory-bandwidth-bound BF16 projections with large
weights run 1.2-2.5x faster on decode when packed online into Marlin uint8b128
W8A16 after checkpoint loading:
  - ParallelLMHead [65536, 5632]: 2.05-2.53x faster (M=1..12), frees 737 MiB/GPU
  - wqkv_gate      [ 8192, 5632]: 1.77-1.98x faster (M=1..12), 1.10x faster (M=512)
  - dense MLP      [>=4096, >=4096]: 1.5-2.0x faster on decode
  - shared_w1      [ 3584, 5632]: 1.22x faster on decode (M<=128)

For large prefill chunks (M > max_m, e.g. M=4096), cuBLAS BF16 Tensor Cores
outperform W8A16 Marlin dequant (2.64 ms vs 3.56 ms on 8192x5632). By default
(`VLLM_NEMOCHONK_ONLINE_W8A16_PREFILL_BF16=1`), linear layers retain their BF16
weight for `M > max_m` (~1.8 GiB/GPU out of 80 GiB) so pure prefill keeps 100%
full BF16 speed while decode and mixed prefill get the full Marlin W8A16 gain.
`ParallelLMHead` never sees large M and always frees its BF16 weight.

Controlled by environment variables (off by default):
  - VLLM_NEMOCHONK_ONLINE_W8A16=1               Enable online Marlin W8A16
  - VLLM_NEMOCHONK_ONLINE_W8A16_LM_HEAD=1       Include ParallelLMHead (default 1)
  - VLLM_NEMOCHONK_ONLINE_W8A16_MIN_K=4096      Minimum input_dim per rank
  - VLLM_NEMOCHONK_ONLINE_W8A16_MIN_N=3584      Minimum output_dim per rank
  - VLLM_NEMOCHONK_ONLINE_W8A16_PREFILL_BF16=1  Keep BF16 linear weights for M > max_m
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import nn

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    USE_FP32_REDUCE_DEFAULT,
    get_marlin_workspace,
    marlin_make_workspace_new,
    marlin_permute_scales,
)
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types

logger = init_logger(__name__)

_MARLIN_W8_TYPE = scalar_types.uint8b128
_GROUP_SIZE = 128
_WORKSPACES: dict[torch.device, torch.Tensor] = {}
_QUANTIZED_COUNT = 0
_EXTRA_BYTES = 0
_FREED_BYTES = 0


def _env_flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes")


def is_online_w8a16_enabled(*, is_lm_head: bool = False) -> bool:
    if not _env_flag("VLLM_NEMOCHONK_ONLINE_W8A16", "0"):
        return False
    if is_lm_head and not _env_flag("VLLM_NEMOCHONK_ONLINE_W8A16_LM_HEAD", "1"):
        return False
    if not current_platform.is_cuda():
        return False
    cap = current_platform.get_device_capability()
    return cap is not None and cap.major >= 8


def _min_dims() -> tuple[int, int]:
    min_k = int(os.getenv("VLLM_NEMOCHONK_ONLINE_W8A16_MIN_K", "4096"))
    min_n = int(os.getenv("VLLM_NEMOCHONK_ONLINE_W8A16_MIN_N", "3584"))
    return min_k, min_n


def _get_workspace(device: torch.device) -> torch.Tensor:
    ws = _WORKSPACES.get(device)
    if ws is not None:
        return ws
    try:
        ws = get_marlin_workspace(device)
    except Exception:
        ws = marlin_make_workspace_new(device)
    _WORKSPACES[device] = ws
    return ws


@torch.no_grad()
def pack_w8a16_marlin(
    weight_bf16: torch.Tensor, group_size: int = _GROUP_SIZE
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a [N, K] BF16 weight to symmetric INT8 (uint8b128, gs=128)
    and repack into Marlin tile layout."""
    assert weight_bf16.ndim == 2
    n, k = weight_bf16.shape
    assert k % group_size == 0 and n % 64 == 0

    w_t = weight_bf16.t().contiguous()  # [K, N]
    num_groups = k // group_size
    w_g = w_t.view(num_groups, group_size, n).float()
    amax = w_g.abs().amax(dim=1, keepdim=True).clamp(min=1e-7)
    scales_bf16 = (amax / 127.0).squeeze(1).to(torch.bfloat16).contiguous()

    # Quantize with the exact BF16 scales Marlin multiplies by at runtime.
    q = (
        torch.round(w_g / scales_bf16.float().unsqueeze(1))
        .clamp(-127, 127)
        .to(torch.int32)
        + 128
    )
    q_kn = q.view(k // 4, 4, n)
    q_packed = (
        q_kn[:, 0, :]
        | (q_kn[:, 1, :] << 8)
        | (q_kn[:, 2, :] << 16)
        | (q_kn[:, 3, :] << 24)
    ).contiguous()

    q_repacked = ops.gptq_marlin_repack(q_packed, k, n, 8)
    scales_perm = marlin_permute_scales(scales_bf16, k, n, group_size)
    return q_repacked, scales_perm


def maybe_quantize_layer_to_marlin_w8a16(
    layer: nn.Module, *, is_lm_head: bool = False
) -> bool:
    """Online-quantize an unquantized BF16 Linear or ParallelLMHead to Marlin
    W8A16 in place. Returns True if the layer was quantized."""
    global _QUANTIZED_COUNT, _EXTRA_BYTES, _FREED_BYTES
    if not is_online_w8a16_enabled(is_lm_head=is_lm_head):
        return False
    if hasattr(layer, "_marlin_w8_qweight"):
        return True

    weight = getattr(layer, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or not weight.is_cuda
        or weight.ndim != 2
        or weight.dtype != torch.bfloat16
    ):
        return False

    if getattr(layer, "_is_tied_weight", False):
        return False
    prefix = getattr(layer, "prefix", "")
    if "vision" in prefix or "embed_tokens" in prefix:
        return False

    n, k = int(weight.shape[0]), int(weight.shape[1])
    min_k, min_n = _min_dims()
    if k < min_k or n < min_n:
        return False
    if k % _GROUP_SIZE != 0 or n % 64 != 0:
        return False
    if not torch.isfinite(weight).all():
        return False

    device = weight.device
    orig_bytes = weight.numel() * weight.element_size()
    q_repacked, scales_perm = pack_w8a16_marlin(weight.data, group_size=_GROUP_SIZE)
    new_bytes = (
        q_repacked.numel() * q_repacked.element_size()
        + scales_perm.numel() * scales_perm.element_size()
    )

    keep_bf16 = (not is_lm_head) and _env_flag(
        "VLLM_NEMOCHONK_ONLINE_W8A16_PREFILL_BF16", "1"
    )
    # Crossover M where Marlin W8A16 beats BF16 cuBLAS on SM80:
    #   N >= 4096 (wqkv_gate, dense MLP): W8A16 wins up to M=512 (1.10-1.98x)
    #   3584 <= N < 4096 (shared_w1):     W8A16 wins up to M=128 (1.22x decode)
    if is_lm_head or not keep_bf16:
        max_m = 0  # 0 => always use Marlin W8A16
    else:
        max_m = 512 if n >= 4096 else 128

    layer.register_buffer("_marlin_w8_qweight", q_repacked, persistent=False)
    layer.register_buffer("_marlin_w8_scales", scales_perm, persistent=False)
    layer._marlin_w8_k = k
    layer._marlin_w8_n = n
    layer._marlin_w8_max_m = max_m
    layer._marlin_w8_keep_bf16 = keep_bf16

    if not keep_bf16:
        # Keep a 0-element BF16 Parameter so `.weight.dtype`/`.device` checks
        # stay valid while freeing 100% of the BF16 weight storage.
        layer.register_parameter(
            "weight",
            nn.Parameter(
                torch.empty((0,), dtype=torch.bfloat16, device=device),
                requires_grad=False,
            ),
        )
        _FREED_BYTES += max(0, orig_bytes - new_bytes)
    else:
        _EXTRA_BYTES += new_bytes

    _QUANTIZED_COUNT += 1
    if _QUANTIZED_COUNT == 1 or is_lm_head:
        logger.info(
            "Online Marlin W8A16 (gs=128) active on SM80: quantized %s "
            "[N=%d, K=%d, max_m=%d, keep_bf16=%s] (%d layers, +%.1f MiB W8 / -%.1f MiB freed on %s).",
            prefix or layer.__class__.__name__,
            n,
            k,
            max_m,
            keep_bf16,
            _QUANTIZED_COUNT,
            _EXTRA_BYTES / (1024 * 1024),
            _FREED_BYTES / (1024 * 1024),
            device,
        )
    return True


def apply_marlin_w8a16(
    layer: nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Execute a layer quantized by `maybe_quantize_layer_to_marlin_w8a16`."""
    k: int = layer._marlin_w8_k
    n: int = layer._marlin_w8_n
    max_m: int = layer._marlin_w8_max_m

    orig_shape = x.shape
    x_2d = x.reshape(-1, k)
    m = x_2d.shape[0]

    # Large prefill chunks stay on BF16 cuBLAS when BF16 weight is retained.
    if max_m > 0 and m > max_m and layer._marlin_w8_keep_bf16:
        out = F.linear(x_2d, layer.weight, bias)
        if out_dtype is not None and out.dtype != out_dtype:
            out = out.to(out_dtype)
        if len(orig_shape) != 2:
            out = out.reshape(*orig_shape[:-1], n)
        return out

    qweight: torch.Tensor = layer._marlin_w8_qweight
    scales: torch.Tensor = layer._marlin_w8_scales
    if x_2d.dtype != torch.bfloat16:
        x_2d = x_2d.to(torch.bfloat16)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()

    ws = _get_workspace(x_2d.device)
    bias_bf16 = (
        bias.to(torch.bfloat16)
        if bias is not None and bias.dtype != torch.bfloat16
        else bias
    )

    out = ops.marlin_gemm(
        x_2d,
        None,
        qweight,
        bias_bf16,
        scales,
        None,
        None,
        ws,
        _MARLIN_W8_TYPE,
        m,
        n,
        k,
        False,  # use_atomic_add
        USE_FP32_REDUCE_DEFAULT,
        False,  # is_zp_float
    )
    if out_dtype is not None and out.dtype != out_dtype:
        out = out.to(out_dtype)
    if len(orig_shape) != 2:
        out = out.reshape(*orig_shape[:-1], n)
    return out
