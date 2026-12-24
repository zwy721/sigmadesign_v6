#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>>.work/train.lock
flock -n 9
test ! -e STOP.json
test ! -e .work/editor_done.json
trap 'echo "DDP exit=$?";date -Is' EXIT
export CUDA_VISIBLE_DEVICES=5,6,7 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
"$PY" -B -u -m torch.distributed.run --nnodes=1 --nproc_per_node=3 --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 code/editor.py
