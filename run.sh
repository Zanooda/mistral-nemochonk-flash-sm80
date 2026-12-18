#!/usr/bin/env bash
# Default launcher for Mistral 5 Flash (NemoChonk-Flash-422B-A24B-Preview)
# on 8x CMP 170HX (SM80): TP=4, PP=2 (28,24 split with MTP), 3-token MTP,
# BF16 Sparse MQA KV cache, Humming W4A16 MXFP4 MoE, port 8099.
# Auto-builds the thin Docker image and native/sm80_nemochonk_ops.so on first run.
#
# Examples:
#   ./run.sh                                          # TP=4, PP=2 + MTP K=3 (default)
#   ./run.sh --tp8                                    # TP=8, PP=1 + MTP K=3
#   ./run.sh --no-mtp                                 # TP=4, PP=2 without MTP
#   ./run.sh --model /path/to/NemoChonk-Flash-422B    # custom checkpoint path
#   NEMOCHONK_DRY_RUN=1 ./run.sh                      # print docker command only
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/launch/run-nemochonk.sh" "$@"
