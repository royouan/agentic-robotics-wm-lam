#!/bin/bash
# TinyAstral-4B with LoRA loading on 8510
. "$(dirname "$0")/env_grpo.sh"; cd $T
C=$(dirname $(dirname $(ls $P/vv/lib/python*/site-packages/nvidia/cu*/bin/nvcc | head -1)))
curl -s -m 3 -o /dev/null 127.0.0.1:$TA_PORT0/v1/models && { echo already up; exit; }
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4 VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_HOME=$C PATH=$P/vv/bin:$C/bin:$PATH nohup setsid $P/vv/bin/vllm serve $W/4b --served-model-name qwen --host 127.0.0.1 --port $TA_PORT0 --dtype bfloat16 --max-model-len 32768 --max-num-seqs 16 --gpu-memory-utilization 0.25 --kv-cache-memory-bytes 12G --attention-backend FLASH_ATTN --mm-encoder-attn-backend FLASH_ATTN --limit-mm-per-prompt '{"image":8}' --enable-lora --max-lora-rank 16 --max-loras 4 > logs/vllm-$TA_PORT0.log 2>&1 < /dev/null & echo $! > logs/vllm-$TA_PORT0.pid
