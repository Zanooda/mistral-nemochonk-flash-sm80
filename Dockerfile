# Thin zero-CUDA-compile image for Mistral 5 (NemoChonk) on SM80 (CMP 170HX / A100).
#
# Starts from the official upstream vLLM nightly matching Mistral's fork base
# commit (5443de9e), installs the incremental Python dependencies (mistral-common
# 2.x for tekken v15, humming-kernels NVRTC JIT for SM80 MXFP4 MoE), and overlays
# Mistral's pure-Python vllm/ package while preserving all precompiled CUDA .so ops.
#
# Hardware-specific SM80 patches live under ./overlay/ and are bind-mounted at
# runtime by launch/run-nemochonk.sh so they can be iterated without rebuilding.

ARG VLLM_BASE_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2
FROM vllm/vllm-openai:nightly-${VLLM_BASE_COMMIT}

ARG FORK_REPO=https://github.com/mistral/Mistral5-NemoChonk-Preview
ARG FORK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3

RUN set -eux; \
    mkdir -p /tmp/fork; \
    curl -fsSL "${FORK_REPO}/archive/${FORK_COMMIT}.tar.gz" \
        | tar -xz -C /tmp/fork --strip-components=1; \
    python3 -c "import torch; print('base torch:', torch.__version__, 'cuda:', torch.version.cuda)"; \
    pip install --no-cache-dir --upgrade-strategy only-if-needed \
        "mistral_common[image]>=2.0.0rc1" \
        "ijson" \
        "humming-kernels[cu13]==0.1.20" \
        "flashinfer-python==0.7.6.post1" \
        "nvidia-cudnn-frontend>=1.33.0"; \
    python3 -c "import torch; assert torch.__version__.startswith('2.14.0') and torch.version.cuda, (torch.__version__, torch.version.cuda)"; \
    VLLM_DIR="$(python3 -c 'import os, vllm; print(os.path.dirname(vllm.__file__))')"; \
    cp -a /tmp/fork/vllm/. "${VLLM_DIR}/"; \
    rm -rf /tmp/fork; \
    python3 -c "import humming, mistral_common; import vllm.models.mistral.mistral_large5.nvidia.model; print('OK:', mistral_common.__version__)"
