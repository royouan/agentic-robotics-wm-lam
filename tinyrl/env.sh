# T: work folder (default: this repository). LANE: GPU index; each lane has its own vLLM, SAM3 server and renderer
export T=${T:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.."; pwd)} LANE=${LANE:-0}; export P=$T/pp W=$T/weights LOCAL=$T/tmp/local$LANE; mkdir -p $LOCAL $T/tmp/triton $T/logs
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$LOCAL CUDA_VISIBLE_DEVICES=$LANE SAM_PORT=$((8134 + LANE)) VLLM_CACHE_ROOT=$T/tmp/vllm$LANE HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
