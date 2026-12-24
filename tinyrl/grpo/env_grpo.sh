# one lane = one GPU: vLLM with LoRA on 8510+LANE, SAM3 on 8134+LANE
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
export TA_ROOT=$T TA_GPUS=1 TA_PORT0=$((8510 + LANE)) TA_CODE=$T/tinyrl/grpo TA_BASE300=libero_base
export USE_HUB_KERNELS=0
[ -x "$(command -v g++)" ] || export FLA_TILELANG=0      # without g++ the TileLang kernels cannot be compiled; use the Triton ones
