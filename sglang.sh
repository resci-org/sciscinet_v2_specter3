#!/usr/bin/env bash
# This Source Code Form is subject to the terms of the MIT
# License. If a copy of the same was not distributed with this
# file, You can obtain one at
# https://github.com/resci-org/sciscinet_v2_specter3/blob/main/LICENSE

# Usage: ./sglang.sh base  or  ./sglang.sh large
# Client: 8 concurrent POSTs to /v1/embeddings, 128 papers per POST.
# {"input": [[...], [...]], "encoding_format": "base64", "model": "<checkpoint>"}
# Decode each vector as little-endian FP32 and L2-normalize before the FP16 cast.
set -euo pipefail

model=${1:-base}
if (( $# > 1 )); then echo "Usage: $0 [base|large]" >&2; exit 2; fi
case "$model" in
    base|large) ;;
    *) echo "Usage: $0 [base|large]" >&2; exit 2 ;;
esac

# Use the active environment, with the pod's mlx installation as a fallback.
models_dir=${MODELS_DIR:-/home/ubuntu/models}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.0}
export PATH="$CUDA_HOME/bin:$PATH:/home/ubuntu/miniconda3/envs/mlx/bin"
export HF_HOME=${HF_HOME:-"$models_dir/.cache/huggingface"}
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

checkpoint="$models_dir/specter3-$model"
prefill=${PREFILL_TOKENS:-65536}
slots=${MAX_REQUESTS:-512}
fraction=${MEM_FRACTION:-0.45}
port=${PORT:-30000}
printf 'SPECTER3-%s | prefill=%s | slots=%s | static fraction=%s | localhost:%s\n' \
    "$model" "$prefill" "$slots" "$fraction" "$port"
[[ -f "$checkpoint/config.json" ]] || { echo "Missing checkpoint at $checkpoint" >&2; exit 1; }
checkpoint=$(cd -P -- "$checkpoint" && pwd -P)

# Each paper is independent. No prefix reuse, decoding, or physical KV pool.
# 8192 is server headroom. Apply the 4096-token document cap on the client.
exec sglang serve --model-path "$checkpoint" \
    --host 127.0.0.1 --port "$port" \
    --is-embedding --dtype bfloat16 --attention-backend fa3 \
    --skip-tokenizer-init --disable-normalize-embedding \
    --enable-fused-qk-norm-rope \
    --disable-radix-cache --chunked-prefill-size -1 \
    --prefill-only-disable-kv-cache \
    --disable-prefill-cuda-graph --disable-decode-cuda-graph \
    --context-length 8192 \
    --mem-fraction-static "$fraction" \
    --max-running-requests "$slots" \
    --max-prefill-tokens "$prefill"
