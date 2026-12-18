"""CPU-only unit tests verifying the SM80 and PP=2 overlay patches for
Mistral 5 Flash (NemoChonk-Flash-422B-A24B-Preview) inside nemochonk-vllm:sm80.

Runs with zero GPU allocation so it is safe while another container is serving.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


def test_overlay_imports():
    import vllm.distributed.device_communicators.custom_all_reduce as custom_ar
    import vllm.model_executor.layers.fused_moe.oracle.mxfp4 as oracle_mxfp4
    import vllm.model_executor.layers.sparse_attn_indexer as sai
    import vllm.models.mistral.mistral_large5.nvidia.indexer as ml5_idx
    import vllm.models.mistral.mistral_large5.nvidia.model as ml5_model
    import vllm.models.mistral.mistral_large5.nvidia.moe as ml5_moe
    import vllm.models.mistral.mistral_large5.nvidia.mtp as ml5_mtp
    import vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts as ml5_mxfp4
    import vllm.models.mistral.mistral_large5.nvidia.sparse_mqa as ml5_mqa
    import vllm.v1.attention.backends.mla.indexer as mla_idx
    import vllm.v1.attention.ops.fp8_sm80 as fp8_sm80
    import vllm.v1.attention.ops.mqa_logits_triton as mqa_triton
    import vllm.v1.core.sched.scheduler as sched

    assert all(
        m is not None
        for m in (
            custom_ar,
            oracle_mxfp4,
            sai,
            ml5_idx,
            ml5_model,
            ml5_moe,
            ml5_mtp,
            ml5_mxfp4,
            ml5_mqa,
            mla_idx,
            fp8_sm80,
            mqa_triton,
            sched,
        )
    )


def test_mxfp4_min_capability_and_sm80_humming_routing():
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        _humming_lacks_activation,
        _resolve_humming_activation_key,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8Dynamic128Sym,
        kMxfp8Dynamic,
    )
    from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
        MistralBf16Mxfp4Mxfp8RoutedExpertsConfig,
        MistralModelOptMxfp4Mxfp8RoutedExpertsConfig,
    )

    assert MistralModelOptMxfp4Mxfp8RoutedExpertsConfig.get_min_capability() == 80
    assert MistralBf16Mxfp4Mxfp8RoutedExpertsConfig.get_min_capability() == 80

    fake_sm80 = SimpleNamespace(
        is_cuda=lambda: True,
        supports_fp8=lambda: False,
        fp8_dtype=lambda: torch.float8_e4m3fn,
        has_device_capability=lambda cap: cap <= 80,
        is_device_capability=lambda cap: cap in (80, (8, 0)),
        is_device_capability_family=lambda fam: fam == 80,
        device_name="CMP 170HX (SM80)",
    )
    with patch(
        "vllm.model_executor.layers.fused_moe.oracle.mxfp4.current_platform",
        fake_sm80,
    ):
        assert _humming_lacks_activation(kMxfp8Dynamic, False) is True
        assert _humming_lacks_activation(kFp8Dynamic128Sym, False) is True
        assert _humming_lacks_activation(None, False) is False
        assert (
            _resolve_humming_activation_key(
                kMxfp8Dynamic, activation_override_is_set=False
            )
            is None
        )
        assert (
            _resolve_humming_activation_key(None, activation_override_is_set=False)
            is None
        )


def test_sparse_mqa_sm80_capability_and_fp8_guard():
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
        MistralSparseMQABackend,
    )
    from vllm.platforms.interface import DeviceCapability

    assert MistralSparseMQABackend.supports_compute_capability(DeviceCapability(8, 0))
    assert MistralSparseMQABackend.supports_compute_capability(DeviceCapability(9, 0))
    assert MistralSparseMQABackend.supports_compute_capability(DeviceCapability(10, 0))
    assert not MistralSparseMQABackend.supports_compute_capability(
        DeviceCapability(7, 5)
    )


def test_config_auto_kv_cache_defaults_to_bf16_on_sm80():
    from vllm.model_executor.models.config import MistralLarge5ForCausalLMConfig

    fake_sm80 = SimpleNamespace(
        is_cuda=lambda: True,
        supports_fp8=lambda: False,
        is_device_capability_family=lambda fam: fam == 80,
    )
    cache_cfg = SimpleNamespace(
        cache_dtype="auto",
        user_specified_block_size=False,
        block_size=16,
    )
    vllm_cfg = SimpleNamespace(
        kernel_config=SimpleNamespace(enable_flashinfer_autotune=False),
        compilation_config=SimpleNamespace(_attention_ops=[], splitting_ops=[]),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(index_topk=2048),
            multimodal_config=None,
        ),
        cache_config=cache_cfg,
    )
    with (
        patch("vllm.model_executor.models.config.current_platform", fake_sm80),
        patch(
            "vllm.model_executor.models.config.HybridAttentionMambaModelConfig.verify_and_update_config"
        ),
        patch(
            "vllm.models.mistral.mistral_large5.nvidia.fp8_scales.exclude_ml5_modules_without_fp8_scales"
        ),
        patch(
            "vllm.model_executor.models.config._set_deepseek_indexer_logits_dtype"
        ),
        patch(
            "vllm.model_executor.models.config.config_utils.is_runtime_default",
            return_value=False,
        ),
    ):
        MistralLarge5ForCausalLMConfig.verify_and_update_config(vllm_cfg)
    assert cache_cfg.cache_dtype == "bfloat16"
    assert cache_cfg.block_size == 64


def test_mtp_pp2_weight_mapping_and_embed_loading():
    from vllm.models.mistral.mistral_large5.nvidia.mtp import (
        MistralLarge5MTP,
        map_ml5_mtp_weight_name,
    )

    # PP == 1: skip tok_embeddings (shared with target)
    assert (
        map_ml5_mtp_weight_name(
            "tok_embeddings.weight", 52, latent_moe_shortcut=False, load_embed_tokens=False
        )
        is None
    )
    # PP > 1 (non-first rank): map tok_embeddings into draft model.embed_tokens
    assert (
        map_ml5_mtp_weight_name(
            "tok_embeddings.weight", 52, latent_moe_shortcut=False, load_embed_tokens=True
        )
        == "model.embed_tokens.weight"
    )
    assert (
        map_ml5_mtp_weight_name(
            "mm_embeddings.tok_embeddings.weight",
            52,
            latent_moe_shortcut=False,
            load_embed_tokens=True,
        )
        == "model.embed_tokens.weight"
    )
    assert (
        map_ml5_mtp_weight_name(
            "mtp_linear.weight", 52, latent_moe_shortcut=False, load_embed_tokens=True
        )
        == "model.eagle_linear.weight"
    )
    assert (
        map_ml5_mtp_weight_name(
            "mtp_layers.0.attention.wq.weight",
            52,
            latent_moe_shortcut=False,
            load_embed_tokens=True,
        )
        == "model.layers.52.self_attn.wq.weight"
    )

    # Verify instance-level is_checkpoint_tensor_used
    stub_pp0 = SimpleNamespace(has_own_embed_tokens=False)
    stub_pp1 = SimpleNamespace(has_own_embed_tokens=True)
    assert not MistralLarge5MTP.is_checkpoint_tensor_used(stub_pp0, "tok_embeddings.weight")
    assert MistralLarge5MTP.is_checkpoint_tensor_used(stub_pp1, "tok_embeddings.weight")
    assert MistralLarge5MTP.is_checkpoint_tensor_used(stub_pp1, "mtp_linear.weight")
    assert not MistralLarge5MTP.is_checkpoint_tensor_used(stub_pp1, "output.weight")


def test_mla_indexer_skips_deep_gemm_on_sm80():
    from vllm.v1.attention.backends.mla.indexer import _supports_native_decode

    fake_sm80 = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda fam: fam == 80,
    )
    with (
        patch("vllm.v1.attention.backends.mla.indexer.current_platform", fake_sm80),
        patch(
            "vllm.v1.attention.backends.mla.indexer.is_deep_gemm_supported",
            return_value=False,
        ),
    ):
        assert _supports_native_decode(1) is True
        assert _supports_native_decode(2) is True
        assert _supports_native_decode(4) is False


def test_fp8_sm80_lut_exactness_on_cpu():
    from vllm.v1.attention.ops.fp8_sm80 import get_e4m3fn_bf16_lut

    lut = get_e4m3fn_bf16_lut(torch.device("cpu"), nan_value=480.0)
    assert lut.shape == (256,)
    assert lut.dtype == torch.bfloat16
    assert float(lut[0x7F]) == 480.0
    assert float(lut[0xFF]) == -480.0
    # 0x38 is 1.0 in e4m3fn (exp=7, bias=7, mant=0)
    assert float(lut[0x38]) == 1.0
    assert float(lut[0xB8]) == -1.0
    # 0x7E is max finite 448.0
    assert float(lut[0x7E]) == 448.0


def test_hybrid_pattern_pp2_symmetry():
    from vllm.models.mistral.common.layer_pattern import parse_hybrid_layer_pattern

    pattern = (
        "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*"
        "EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
    )
    mixers, ffns = parse_hybrid_layer_pattern(pattern)
    assert len(mixers) == 52
    assert mixers[:26].count("linear_attention") == 20
    assert mixers[26:].count("linear_attention") == 20
    assert mixers[:26].count("full_attention") == 6
    assert mixers[26:].count("full_attention") == 6
    assert ffns[:26].count("moe") == 18
    assert ffns[26:].count("moe") == 18


def test_scheduler_pp2_adaptive_spread_decode(monkeypatch):
    from vllm.v1.core.sched.scheduler import Scheduler, _spread_decode_slots

    monkeypatch.setenv("VLLM_NEMOCHONK_SPREAD_DECODE", "8")
    assert _spread_decode_slots() == 8
    monkeypatch.setenv("VLLM_NEMOCHONK_SPREAD_DECODE", "auto")
    assert _spread_decode_slots() == 8

    # Simulate C=8 running decodes on PP=2 with slots=8, adaptive=True -> cap=4
    reqs = [
        SimpleNamespace(
            request_id=f"r{i}",
            is_prefill_chunk=False,
            num_computed_tokens=100,
            num_prompt_tokens=100,
        )
        for i in range(8)
    ]
    sched = SimpleNamespace(
        spread_decode_slots=8,
        spread_decode_adaptive=True,
        running=reqs,
        waiting=[],
        parallel_config=SimpleNamespace(pipeline_parallel_size=2),
        _spread_admitted=0,
        _spread_step_cap=0,
        _spread_last={"r0": 5, "r1": 5, "r2": 5, "r3": 5, "r4": 4, "r5": 4, "r6": 4, "r7": 4},
        _is_spread_decode=lambda r: Scheduler._is_spread_decode(None, r),
    )
    Scheduler._prepare_spread_decode(sched)
    assert sched._spread_step_cap == 4
    # Least-recently-served (r4..r7) must be rotated to the front
    assert [r.request_id for r in sched.running[:4]] == ["r4", "r5", "r6", "r7"]

    # When a prefill is queued/in-flight, do NOT halve decodes (avoids 2x ITL)
    sched.waiting = [SimpleNamespace(request_id="p0")]
    Scheduler._prepare_spread_decode(sched)
    assert sched._spread_step_cap == 0

    # Verify _mm_needs_full_budget only exempts large uncomputed images overlapping this chunk
    mm_done = SimpleNamespace(
        mm_features=[SimpleNamespace(mm_position=SimpleNamespace(offset=10, length=12))],
        is_prefill_chunk=False,
        num_computed_tokens=100,
        num_prompt_tokens=100,
    )
    mm_small_img = SimpleNamespace(
        mm_features=[SimpleNamespace(mm_position=SimpleNamespace(offset=50, length=64))],
        is_prefill_chunk=True,
        num_computed_tokens=50,
        num_prompt_tokens=5000,
    )
    mm_far_img = SimpleNamespace(
        mm_features=[SimpleNamespace(mm_position=SimpleNamespace(offset=50000, length=700))],
        is_prefill_chunk=True,
        num_computed_tokens=50,
        num_prompt_tokens=60000,
    )
    mm_huge_now = SimpleNamespace(
        mm_features=[SimpleNamespace(mm_position=SimpleNamespace(offset=50, length=700))],
        is_prefill_chunk=True,
        num_computed_tokens=50,
        num_prompt_tokens=5000,
    )
    mm_sched = SimpleNamespace(_is_spread_decode=lambda r: Scheduler._is_spread_decode(None, r))
    assert Scheduler._mm_needs_full_budget(mm_sched, mm_done, 512) is False
    assert Scheduler._mm_needs_full_budget(mm_sched, mm_small_img, 512) is False
    assert Scheduler._mm_needs_full_budget(mm_sched, mm_far_img, 512) is False
    assert Scheduler._mm_needs_full_budget(mm_sched, mm_huge_now, 512) is True


def test_pcie_p2p_custom_allreduce_helpers(monkeypatch):
    from vllm.distributed.device_communicators.custom_all_reduce import (
        _DEFAULT_PCIE_P2P_CUSTOM_AR_MAX_SIZE,
        _allow_pcie_p2p_custom_allreduce,
        _pcie_p2p_custom_ar_max_size,
    )

    monkeypatch.delenv("VLLM_PCIE_P2P_CUSTOM_ALLREDUCE", raising=False)
    assert _allow_pcie_p2p_custom_allreduce() is False

    monkeypatch.setenv("VLLM_PCIE_P2P_CUSTOM_ALLREDUCE", "1")
    assert _allow_pcie_p2p_custom_allreduce() is True

    monkeypatch.setenv("VLLM_PCIE_P2P_CUSTOM_ALLREDUCE", "0")
    assert _allow_pcie_p2p_custom_allreduce() is False

    monkeypatch.delenv("VLLM_PCIE_P2P_CUSTOM_ALLREDUCE_MAX_SIZE", raising=False)
    assert _pcie_p2p_custom_ar_max_size() == _DEFAULT_PCIE_P2P_CUSTOM_AR_MAX_SIZE

    monkeypatch.setenv("VLLM_PCIE_P2P_CUSTOM_ALLREDUCE_MAX_SIZE", "4194304")
    assert _pcie_p2p_custom_ar_max_size() == 4194304


def test_scheduler_prefill_fastlane_and_fair_sharing(monkeypatch):
    from vllm.v1.core.sched.request_queue import FCFSRequestQueue
    from vllm.v1.core.sched.scheduler import (
        Scheduler,
        SchedulingPolicy,
        _max_concurrent_prefills,
        _prefill_fastlane_tokens,
    )
    from vllm.v1.request import RequestStatus

    monkeypatch.setenv("VLLM_NEMOCHONK_PREFILL_FASTLANE_TOKENS", "2048")
    monkeypatch.setenv("VLLM_NEMOCHONK_MAX_CONCURRENT_PREFILLS", "4")
    assert _prefill_fastlane_tokens() == 2048
    assert _max_concurrent_prefills() == 4

    class _Req:
        def __init__(self, rid, num_tokens, cached=0, computed=0, mm_len=0):
            self.request_id = rid
            self.num_tokens = num_tokens
            self.num_prompt_tokens = num_tokens
            self.num_computed_tokens = computed
            self.is_prefill_chunk = computed < num_tokens
            self.status = RequestStatus.WAITING if computed == 0 else RequestStatus.RUNNING
            self._cached = cached
            self.mm_features = (
                [SimpleNamespace(mm_position=SimpleNamespace(offset=0, length=mm_len))]
                if mm_len
                else []
            )

    def mk(rid, num_tokens, cached=0, computed=0, mm_len=0):
        return _Req(rid, num_tokens, cached, computed, mm_len)

    sched = SimpleNamespace(
        policy=SchedulingPolicy.FCFS,
        prefill_fastlane_tokens=2048,
        max_concurrent_prefills=4,
        cache_config=SimpleNamespace(enable_prefix_caching=True, block_size=320),
        kv_cache_manager=SimpleNamespace(get_num_cached_tokens=lambda r: r._cached),
        waiting=FCFSRequestQueue(),
        _is_spread_decode=lambda r: Scheduler._is_spread_decode(None, r),
    )
    sched._waiting_uncached_tokens = lambda r: Scheduler._waiting_uncached_tokens(sched, r)

    for r in (
        mk("cold_200k", 200_000, cached=0),
        mk("cold_150k", 150_000, cached=0),
        mk("cached_100k", 100_000, cached=99_800),
        mk("short_500", 500, cached=0),
    ):
        sched.waiting.add_request(r)

    Scheduler._reorder_waiting_fastlane(sched)
    assert [r.request_id for r in sched.waiting] == [
        "cached_100k",
        "short_500",
        "cold_200k",
        "cold_150k",
    ]

    # Cached image in waiting should NOT trigger full-budget lift; uncached should
    assert Scheduler._mm_needs_full_budget(sched, mk("mm_hit", 5000, cached=4500, mm_len=1024), 512) is False
    assert Scheduler._mm_needs_full_budget(sched, mk("mm_miss", 5000, cached=0, mm_len=1024), 512) is True



