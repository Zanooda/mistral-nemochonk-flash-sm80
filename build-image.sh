#!/usr/bin/env bash
# Build the thin zero-CUDA-compile nemochonk-vllm:sm80 image.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_TAG="${NEMOCHONK_IMAGE:-nemochonk-vllm:sm80}"

echo "Building ${IMAGE_TAG} from ${SCRIPT_DIR}/Dockerfile (no CUDA compilation)..."
exec docker build -t "${IMAGE_TAG}" "${SCRIPT_DIR}"
