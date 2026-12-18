#!/bin/bash
# Core launcher for Mistral 5 Flash (NemoChonk-Flash-422B-A24B-Preview) on
# 8x CMP 170HX (SM80, 80 GB VRAM, PCIe Gen4 x16, BAR1 P2P) using the thin
# zero-CUDA-compile nemochonk-vllm:sm80 image + bind-mounted SM80/PP=2 Python
# overlays from ./overlay/vllm.
#
# Default OpenAI-compatible serving contract:
#   - container name: nemochonk
#   - port:           8099 -> 8000
#   - served model:   nemochonk-flash
#   - topology:       TP=4, PP=2 (28,24 split with MTP; 26,26 without MTP)
#   - max context:    1048576 (1M)
#   - KV cache:       bfloat16 (~12 GB / 1M tokens -> ~20M token capacity on 8x80 GB)
#   - MoE backend:    humming W4A16 MXFP4 (SM80 NVRTC JIT, CLAMPED_RELU2_NO_MUL)
#   - spec decode:    3-token MTP (--speculative-config '{"method":"mtp","num_speculative_tokens":3}')
#   - parsers:        mistral tool + reasoning, prompt_tokens_details, 16 images
#
# Usage:
#   launch/run-nemochonk.sh [--model PATH] [--tp4pp2 | --tp8] [--mtp | --no-mtp]
#                           [--maxlen N] [--port N] [--served-name NAME]
#                           [--kv-dtype bfloat16] [--dry-run]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

IMG="${NEMOCHONK_IMAGE:-nemochonk-vllm:sm80}"
VLLM_SITE_DIR="${NEMOCHONK_VLLM_SITE_DIR:-/usr/local/lib/python3.14/dist-packages/vllm}"
OVERLAY_DIR="${NEMOCHONK_OVERLAY_DIR:-$REPO_ROOT/overlay/vllm}"
MODEL="${NEMOCHONK_MODEL:-/models/NemoChonk-Flash-422B-A24B-Preview}"

MAXLEN="${NEMOCHONK_MAXLEN:-1048576}"
PORT="${NEMOCHONK_PORT:-8099}"
SERVED_NAME="${NEMOCHONK_SERVED_NAME:-nemochonk-flash}"
CONTAINER_NAME="${NEMOCHONK_CONTAINER_NAME:-nemochonk}"

TP="${NEMOCHONK_TP:-4}"
PP="${NEMOCHONK_PP:-2}"
PARTITION="${VLLM_PP_LAYER_PARTITION:-}"
# Keep physical PCIe switch pairs {0,1}/{2,3} and {4,5}/{6,7} inside the same TP group.
GPUS="${NEMOCHONK_GPUS:-0,1,2,3,4,5,6,7}"

MEMUTIL="${NEMOCHONK_MEMUTIL:-0.95}"
MAXSEQS="${NEMOCHONK_MAX_SEQS:-32}"
# 4096 halves the PP=2 prefill pipeline bubble vs 8192 (6.6k vs 6.5k tok/s at 65k C=1).
BATCH_TOKENS="${NEMOCHONK_BATCH_TOKENS:-4096}"
KV_DTYPE="${NEMOCHONK_KV_DTYPE:-bfloat16}"

# Prevent CUDA Hyper-Q false dependencies between blocking PP NCCL streams and
# compute/graph streams (critical for PP=2 decode throughput).
CUDA_MAX_CONN="${NEMOCHONK_CUDA_MAX_CONNECTIONS:-32}"
NCCL_HIGH_PRIO="${NEMOCHONK_NCCL_HIGH_PRIORITY:-1}"

# Adaptive fair-LRU decode spreading across PP stages + mixed text-prefill cap.
# Pure prefill (when nobody is decoding) still runs at full BATCH_TOKENS (4096).
# Once live decode is active, background text prefills cap at 512 tokens/step so
# active decode streams never stall behind 600 ms prefill chunks.
SPREAD_DECODE="${NEMOCHONK_SPREAD_DECODE:-}"
SPREAD_ADAPTIVE="${NEMOCHONK_SPREAD_ADAPTIVE:-1}"
MIXED_PREFILL_TOKENS="${NEMOCHONK_MIXED_PREFILL_TOKENS:-512}"
MIXED_DECODE_INTERLEAVE="${NEMOCHONK_MIXED_DECODE_INTERLEAVE:-1}"
# Prevent a single giant cold prefill from head-of-line blocking short / prefix-
# cached follow-up sessions (fast-lane <= 2048 uncached tokens) or starving
# other concurrent cold prefills (fair round-robin across up to 4 prefills).
PREFILL_FASTLANE_TOKENS="${NEMOCHONK_PREFILL_FASTLANE_TOKENS:-2048}"
MAX_CONCURRENT_PREFILLS="${NEMOCHONK_MAX_CONCURRENT_PREFILLS:-4}"
# Capture Breakable/Piecewise CUDA graphs up to 576 tokens so 512-token mixed
# prefill+decode steps replay from CUDA graphs instead of eager Python dispatch.
MAX_PREFILL_CG_TOKENS="${NEMOCHONK_MAX_PREFILL_CG_TOKENS:-576}"

# PCIe 4.0 x16 BAR1 P2P AllReduce + Breakable CUDA graphs (skip TorchInductor).
# Default uses FlashInfer's auto-tuned PCIe IPC AllReduce (+18-28% decode over CustomAllreduce).
# Set NEMOCHONK_FLASHINFER_PCIE_IPC=0 to fall back to Patch 0006 CustomAllreduce (or both 0 for NCCL).
FLASHINFER_PCIE_IPC="${NEMOCHONK_FLASHINFER_PCIE_IPC:-1}"
PCIE_P2P_AR="${NEMOCHONK_PCIE_P2P_AR:-1}"
PCIE_P2P_AR_MAX_SIZE="${NEMOCHONK_PCIE_P2P_AR_MAX_SIZE:-}"
BREAKABLE_CG="${NEMOCHONK_BREAKABLE_CUDAGRAPH:-1}"

MTP_ENABLED="${NEMOCHONK_MTP:-1}"
MTP_TOKENS="${NEMOCHONK_MTP_TOKENS:-3}"
MTP_LOCAL_ARGMAX="${NEMOCHONK_MTP_LOCAL_ARGMAX:-1}"

# SM80 kernel optimizations (all verified on CMP 170HX):
#   - TOPK_BACKEND=per_row:     2.7x faster SM80 DSA indexer top-k (66us vs 179us)
#   - ONLINE_W8A16=1:           online Marlin INT8 (gs=128) for large BF16 dense
#                               layers (wqkv_gate, dense MLP) + ParallelLMHead
#                               (1.6-2.5x faster decode, BF16 cuBLAS for M>512 prefill)
#   - FUSED_GDP_SM80=1:         8.8x faster bit-exact fused Triton GDP decode kernel
#   - SM80_NATIVE_OPS=1:        standalone nvcc SM80 CUDA exact FP32 router GEMV
#                               (1.4-2.8x) + Tensor-Core fused-next_n MQA logits (3.3x @ B=1)
#   - ROUTED_MOE_OVERLAP=1:     lossless side-stream overlap of Humming MXFP4 MoE
#                               with mixer + shared experts across all 36 MoE layers
TOPK_BACKEND="${NEMOCHONK_TOPK_BACKEND:-per_row}"
ONLINE_W8A16="${NEMOCHONK_ONLINE_W8A16:-1}"
ONLINE_W8A16_LM_HEAD="${NEMOCHONK_ONLINE_W8A16_LM_HEAD:-1}"
ONLINE_W8A16_MIN_K="${NEMOCHONK_ONLINE_W8A16_MIN_K:-4096}"
ONLINE_W8A16_MIN_N="${NEMOCHONK_ONLINE_W8A16_MIN_N:-3584}"
ONLINE_W8A16_PREFILL_BF16="${NEMOCHONK_ONLINE_W8A16_PREFILL_BF16:-1}"
FUSED_GDP_SM80="${NEMOCHONK_FUSED_GDP_SM80:-1}"
FUSED_GDP_PREFILL_SM80="${NEMOCHONK_FUSED_GDP_PREFILL_SM80:-1}"
SM80_NATIVE_OPS="${NEMOCHONK_SM80_NATIVE_OPS:-1}"
ROUTED_MOE_OVERLAP="${NEMOCHONK_ROUTED_MOE_OVERLAP:-0}"

CACHE_DIR="${NEMOCHONK_CACHE_DIR:-$HOME/.cache/nemochonk}"
PROFILE="${NEMOCHONK_PROFILE:-0}"
PROFILE_DIR="${NEMOCHONK_PROFILE_DIR:-$HOME/nemochonk-prof}"
PROFILE_ITERS="${NEMOCHONK_PROFILE_MAX_ITERS:-6}"
DRY="${NEMOCHONK_DRY_RUN:-0}"

while [ $# -gt 0 ]; do
  case "$1" in
    --model)          MODEL="$2"; shift 2 ;;
    --tp4pp2)         TP=4; PP=2; shift ;;
    --tp8)            TP=8; PP=1; shift ;;
    --mtp)            MTP_ENABLED=1; shift ;;
    --no-mtp)         MTP_ENABLED=0; shift ;;
    --mtp-tokens)     MTP_ENABLED=1; MTP_TOKENS="$2"; shift 2 ;;
    --maxlen)         MAXLEN="$2"; shift 2 ;;
    --port)           PORT="$2"; shift 2 ;;
    --served-name)    SERVED_NAME="$2"; shift 2 ;;
    --container-name) CONTAINER_NAME="$2"; shift 2 ;;
    --kv-dtype)       KV_DTYPE="$2"; shift 2 ;;
    --profile)        PROFILE=1; shift ;;
    --profile-dir)    PROFILE=1; PROFILE_DIR="$2"; shift 2 ;;
    --profile-iters)  PROFILE=1; PROFILE_ITERS="$2"; shift 2 ;;
    --dry-run)        DRY=1; shift ;;
    *) echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
  esac
done

# ---- validate topology & PP layer partition --------------------------------------
if ! [[ "$TP" =~ ^(1|2|4|8)$ && "$PP" =~ ^(1|2|4|8)$ ]] || (( TP * PP != 8 )); then
  echo "ERROR: NEMOCHONK_TP * NEMOCHONK_PP must equal 8 (got TP=$TP PP=$PP)." >&2
  exit 1
fi
# NemoChonk-Flash has 52 hybrid decoder blocks (40 GDP + 12 Sparse MQA).
# Under PP=2 with MTP K=3 + W8A16 lm_head + local argmax reduction on PP1,
# 28,24 balances PP0 and PP1 compute cleanly (without MTP, 26,26 is symmetric).
if (( PP > 1 )); then
  if [ -z "$PARTITION" ]; then
    if (( PP == 2 )) && [ "$MTP_ENABLED" = "1" ]; then
      PARTITION="28,24"
    elif (( 52 % PP == 0 )); then
      PARTITION="$(IFS=,; parts=(); for ((i=0; i<PP; i++)); do parts+=("$((52 / PP))"); done; echo "${parts[*]}")"
    else
      echo "ERROR: set VLLM_PP_LAYER_PARTITION summing to 52 for PP=$PP." >&2
      exit 1
    fi
  fi
  IFS=, read -r -a LAYERS <<< "$PARTITION"
  SUM=0
  for n in "${LAYERS[@]}"; do
    if ! [[ "$n" =~ ^[1-9][0-9]*$ ]]; then
      echo "ERROR: invalid VLLM_PP_LAYER_PARTITION=$PARTITION" >&2
      exit 1
    fi
    SUM=$((SUM + n))
  done
  if (( ${#LAYERS[@]} != PP || SUM != 52 )); then
    echo "ERROR: VLLM_PP_LAYER_PARTITION=$PARTITION must have $PP stages summing to 52." >&2
    exit 1
  fi
fi

# ---- pin exact GPU rank order by UUID --------------------------------------------
IFS=, read -r -a GPU_LIST <<< "$GPUS"
if (( ${#GPU_LIST[@]} != 8 )); then
  echo "ERROR: NEMOCHONK_GPUS must list 8 GPUs (got: $GPUS)." >&2
  exit 1
fi
DEVICE_ENV=()
if [ "${NEMOCHONK_PIN_DEVICE_ORDER:-1}" = "1" ]; then
  declare -A UUID_BY_INDEX KNOWN_UUID SEEN_UUID
  while IFS=, read -r idx uuid; do
    UUID_BY_INDEX["$idx"]="${uuid// /}"
    KNOWN_UUID["${uuid// /}"]=1
  done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
  CUDA_GPUS=""
  for gpu in "${GPU_LIST[@]}"; do
    if [[ "$gpu" =~ ^[0-9]+$ ]]; then
      uuid="${UUID_BY_INDEX[$gpu]:-}"
    elif [[ "$gpu" =~ ^GPU-[a-fA-F0-9-]+$ ]]; then
      uuid=""
      [ -z "${KNOWN_UUID[$gpu]:-}" ] || uuid="$gpu"
    else
      uuid=""
    fi
    if [ -z "$uuid" ] || [ -n "${SEEN_UUID[$uuid]:-}" ]; then
      echo "ERROR: unknown or duplicate GPU in NEMOCHONK_GPUS: $gpu" >&2
      exit 1
    fi
    SEEN_UUID["$uuid"]=1
    CUDA_GPUS="${CUDA_GPUS:+$CUDA_GPUS,}$uuid"
  done
  DEVICE_ENV=(-e CUDA_DEVICE_ORDER=PCI_BUS_ID -e CUDA_VISIBLE_DEVICES="$CUDA_GPUS")
fi

# ---- verify local checkpoint, image, and overlays --------------------------------
if [ -z "$MODEL" ] || [ ! -d "$MODEL" ]; then
  echo "ERROR: model directory not found: ${MODEL:-<empty>}" >&2
  echo "       Pass --model <path> or set NEMOCHONK_MODEL=/models/NemoChonk-Flash-422B-A24B-Preview." >&2
  exit 1
fi
MODEL="$(cd "$MODEL" && pwd)"
if [ ! -f "$MODEL/params.json" ] || [ ! -f "$MODEL/consolidated.safetensors.index.json" ]; then
  if [ "$DRY" != "1" ]; then
    echo "ERROR: $MODEL is missing params.json or consolidated.safetensors.index.json." >&2
    exit 1
  else
    echo "WARNING: $MODEL does not have params.json/index.json yet (continuing because --dry-run is set)." >&2
  fi
fi
if ! docker image inspect "$IMG" >/dev/null 2>&1; then
  if [ "$DRY" = "1" ]; then
    echo "NOTE: Docker image $IMG not found locally (would run $REPO_ROOT/build-image.sh)." >&2
  else
    echo "Docker image $IMG not found locally — building via $REPO_ROOT/build-image.sh..."
    NEMOCHONK_IMAGE="$IMG" "$REPO_ROOT/build-image.sh"
  fi
fi
if [ ! -d "$OVERLAY_DIR" ]; then
  echo "ERROR: overlay directory $OVERLAY_DIR not found." >&2
  exit 1
fi
OVERLAY_DIR="$(cd "$OVERLAY_DIR" && pwd)"

NATIVE_CU="$REPO_ROOT/native/sm80_nemochonk_ops.cu"
NATIVE_SO="$REPO_ROOT/native/sm80_nemochonk_ops.so"
if [ "$SM80_NATIVE_OPS" = "1" ] && [ -f "$NATIVE_CU" ] && { [ ! -f "$NATIVE_SO" ] || [ "$NATIVE_CU" -nt "$NATIVE_SO" ]; }; then
  if [ "$DRY" = "1" ]; then
    echo "NOTE: $NATIVE_SO missing or older than $NATIVE_CU (would run $REPO_ROOT/native/build_sm80_ops.sh)." >&2
  else
    echo "Building SM80 native CUDA ops ($NATIVE_SO)..."
    NEMOCHONK_IMAGE="$IMG" "$REPO_ROOT/native/build_sm80_ops.sh"
  fi
fi

OVERLAY_MOUNTS=()
while IFS= read -r -d '' file; do
  rel="${file#"$OVERLAY_DIR"/}"
  OVERLAY_MOUNTS+=(-v "$file:$VLLM_SITE_DIR/$rel:ro")
done < <(find "$OVERLAY_DIR" -type f -name '*.py' -print0 | sort -z)
if [ -f "$NATIVE_SO" ]; then
  SITE_ROOT="$(dirname "$VLLM_SITE_DIR")"
  OVERLAY_MOUNTS+=(-v "$NATIVE_SO:$SITE_ROOT/sm80_nemochonk_ops.so:ro")
fi
OVERLAY_COUNT=$(( ${#OVERLAY_MOUNTS[@]} / 2 ))
echo "mounting $OVERLAY_COUNT SM80/PP overlay file(s) over $IMG"

# ---- build spec, kernel, cache, and PP args --------------------------------------
SPEC_ARGS=()
if [ "$MTP_ENABLED" = "1" ]; then
  if [ "$MTP_LOCAL_ARGMAX" = "1" ]; then
    SPEC_JSON="{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_TOKENS,\"use_local_argmax_reduction\":true}"
  else
    SPEC_JSON="{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_TOKENS}"
  fi
  SPEC_ARGS=(--speculative-config "$SPEC_JSON")
fi

KERNEL_ARGS=()
if [ -n "$TOPK_BACKEND" ]; then
  KERNEL_ARGS=(--kernel-config "{\"sparse_indexer_topk_backend\":\"$TOPK_BACKEND\"}")
fi

SM80_OPT_ENV=(
  -e VLLM_NEMOCHONK_ONLINE_W8A16="$ONLINE_W8A16"
  -e VLLM_NEMOCHONK_ONLINE_W8A16_LM_HEAD="$ONLINE_W8A16_LM_HEAD"
  -e VLLM_NEMOCHONK_ONLINE_W8A16_MIN_K="$ONLINE_W8A16_MIN_K"
  -e VLLM_NEMOCHONK_ONLINE_W8A16_MIN_N="$ONLINE_W8A16_MIN_N"
  -e VLLM_NEMOCHONK_ONLINE_W8A16_PREFILL_BF16="$ONLINE_W8A16_PREFILL_BF16"
  -e VLLM_NEMOCHONK_FUSED_GDP_SM80="$FUSED_GDP_SM80"
  -e VLLM_NEMOCHONK_FUSED_GDP_PREFILL_SM80="$FUSED_GDP_PREFILL_SM80"
  -e VLLM_NEMOCHONK_SM80_NATIVE_OPS="$SM80_NATIVE_OPS"
  -e VLLM_MISTRAL_ROUTED_MOE_OVERLAP="$ROUTED_MOE_OVERLAP"
)

PP_ENV=()
if (( PP > 1 )); then
  PP_ENV=(-e VLLM_PP_LAYER_PARTITION="$PARTITION")
fi
if [ -z "$SPREAD_DECODE" ]; then
  SPREAD_DECODE="$((PP > 1 ? 8 : 0))"
fi
SCHED_ENV=(
  -e VLLM_NEMOCHONK_SPREAD_DECODE="$SPREAD_DECODE"
  -e VLLM_NEMOCHONK_SPREAD_ADAPTIVE="$SPREAD_ADAPTIVE"
  -e VLLM_NEMOCHONK_MIXED_PREFILL_TOKENS="$MIXED_PREFILL_TOKENS"
  -e VLLM_NEMOCHONK_MIXED_DECODE_INTERLEAVE="$MIXED_DECODE_INTERLEAVE"
  -e VLLM_NEMOCHONK_PREFILL_FASTLANE_TOKENS="$PREFILL_FASTLANE_TOKENS"
  -e VLLM_NEMOCHONK_MAX_CONCURRENT_PREFILLS="$MAX_CONCURRENT_PREFILLS"
)

COMP_ARGS=()
if [ -n "$MAX_PREFILL_CG_TOKENS" ] && [ "$MAX_PREFILL_CG_TOKENS" != "0" ]; then
  COMP_ARGS=(--compilation-config "{\"max_prefill_cudagraph_capture_tokens\":$MAX_PREFILL_CG_TOKENS}")
fi

AR_ENV=(-e VLLM_USE_BREAKABLE_CUDAGRAPH="$BREAKABLE_CG")
if [ "$FLASHINFER_PCIE_IPC" = "1" ]; then
  AR_ENV+=(
    -e VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1
    -e VLLM_PCIE_P2P_CUSTOM_ALLREDUCE=0
  )
else
  AR_ENV+=(-e VLLM_PCIE_P2P_CUSTOM_ALLREDUCE="$PCIE_P2P_AR")
  if [ -n "$PCIE_P2P_AR_MAX_SIZE" ]; then
    AR_ENV+=(-e VLLM_PCIE_P2P_CUSTOM_ALLREDUCE_MAX_SIZE="$PCIE_P2P_AR_MAX_SIZE")
  fi
fi

CACHE_MOUNTS=()
CACHE_ENV=()
if [ -n "$CACHE_DIR" ]; then
  [[ "$CACHE_DIR" = /* ]] || CACHE_DIR="$PWD/$CACHE_DIR"
  CACHE_MOUNTS=(
    -v "$CACHE_DIR/triton:/root/.triton"
    -v "$CACHE_DIR/torch:/root/.cache/torch"
    -v "$CACHE_DIR/cute_dsl:/root/.cache/cute_dsl"
    -v "$CACHE_DIR/humming:/root/.cache/humming"
    -v "$CACHE_DIR/flashinfer:/root/.cache/flashinfer"
  )
  CACHE_ENV=(-e CUTE_DSL_CACHE_DIR=/root/.cache/cute_dsl)
fi

PROF_MOUNTS=()
PROF_ARGS=()
if [ "$PROFILE" = "1" ]; then
  [[ "$PROFILE_DIR" = /* ]] || PROFILE_DIR="$PWD/$PROFILE_DIR"
  PROF_MOUNTS=(-v "$PROFILE_DIR:/profiling")
  PROF_ARGS=(
    --profiler-config
    "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"/profiling\",\"max_iterations\":$PROFILE_ITERS,\"torch_profiler_with_stack\":false,\"ignore_frontend\":true}"
  )
fi

CMD=(
  docker run -d --name "$CONTAINER_NAME"
  --runtime=nvidia
  -e NVIDIA_VISIBLE_DEVICES="$GPUS"
  "${DEVICE_ENV[@]}"
  -e NCCL_P2P_LEVEL=SYS
  "${CACHE_ENV[@]}"
  -e HF_HUB_OFFLINE=1
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn
  -e CUTE_DSL_ARCH=sm_80
  "${PP_ENV[@]}"
  "${SCHED_ENV[@]}"
  "${AR_ENV[@]}"
  "${SM80_OPT_ENV[@]}"
  -e CUDA_DEVICE_MAX_CONNECTIONS="$CUDA_MAX_CONN"
  -e TORCH_NCCL_HIGH_PRIORITY="$NCCL_HIGH_PRIO"
  -e PYTHONWARNINGS="ignore:Pydantic serializer warnings:UserWarning"
  -e PYTHONUNBUFFERED=1
  -v "$MODEL:/model:ro"
  "${OVERLAY_MOUNTS[@]}"
  "${CACHE_MOUNTS[@]}"
  "${PROF_MOUNTS[@]}"
  --shm-size=16g
  -p "${PORT}:8000"
  "$IMG"
  /model
  --served-model-name "$SERVED_NAME"
  --tokenizer-mode mistral
  --config-format mistral
  --load-format mistral
  --tensor-parallel-size "$TP"
  --pipeline-parallel-size "$PP"
  --kv-cache-dtype "$KV_DTYPE"
  --max-model-len "$MAXLEN"
  --max-num-batched-tokens "$BATCH_TOKENS"
  --gpu-memory-utilization "$MEMUTIL"
  --max-num-seqs "$MAXSEQS"
  --reasoning-parser mistral
  --tool-call-parser mistral
  --enable-auto-tool-choice
  --enable-prompt-tokens-details
  --limit-mm-per-prompt '{"image":16}'
  --no-enable-flashinfer-autotune
  "${COMP_ARGS[@]}"
  "${KERNEL_ARGS[@]}"
  "${SPEC_ARGS[@]}"
  "${PROF_ARGS[@]}"
)

if [ "$DRY" = "1" ]; then
  printf '+'
  printf ' %q' "${CMD[@]}"
  printf '\n'
  exit 0
fi

if [ -n "$CACHE_DIR" ]; then
  mkdir -p "$CACHE_DIR"/{triton,torch,cute_dsl,humming,flashinfer}
fi
if [ "$PROFILE" = "1" ]; then
  mkdir -p "$PROFILE_DIR"
fi

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
"${CMD[@]}" >/dev/null
echo "Started container '$CONTAINER_NAME' on port $PORT (served-model-name=$SERVED_NAME, TP=$TP PP=$PP, MTP=$MTP_ENABLED K=$MTP_TOKENS, KV=$KV_DTYPE)."
echo "First launch compiles Humming SM80 MXFP4 kernels via NVRTC and caches them in $CACHE_DIR/humming."
echo "Follow logs: docker logs -f $CONTAINER_NAME"
