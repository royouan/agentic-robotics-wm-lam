#!/bin/bash
# SAM3 (8414) + vLLM TinyAstral-4B (8502)
. "$(dirname "$0")/env.sh"; mkdir -p $T/logs
export GUAVA_REPO=$T/guava SAM3_CKPT=$W/sam3.pt
if ! curl -s -m 3 -o /dev/null 127.0.0.1:8414/health; then
  (cd $T; OMP_NUM_THREADS=2 nohup setsid $P/guava/.venv-sam3/bin/python -u $T/scripts/sam.py > $T/logs/sam3.log 2>&1 < /dev/null & echo $! > $T/logs/sam3.pid)
fi
C=$(dirname $(dirname $(ls $P/vv/lib/python*/site-packages/nvidia/cu*/bin/nvcc | head -1)))
if ! curl -s -m 3 -o /dev/null 127.0.0.1:8502/v1/models; then
  (cd $T; VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4 VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_HOME=$C PATH=$P/vv/bin:$C/bin:$PATH nohup setsid $P/vv/bin/vllm serve $W/4b --served-model-name qwen --host 127.0.0.1 --port 8502 --dtype bfloat16 --max-model-len 32768 --max-num-seqs 16 --gpu-memory-utilization 0.25 --kv-cache-memory-bytes 12G --attention-backend FLASH_ATTN --mm-encoder-attn-backend FLASH_ATTN --limit-mm-per-prompt '{"image":8}' > $T/logs/vllm-8502.log 2>&1 < /dev/null & echo $! > $T/logs/vllm-8502.pid)
fi
