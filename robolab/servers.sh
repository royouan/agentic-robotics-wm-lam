#!/bin/bash
# planner (vLLM, port 18502) and SAM3 (port 18415), both on the same single GPU, local connections only
. "$(dirname "$0")/env.sh"; mkdir -p $R/logs; cd $R; unset PYTHONPATH
if ! curl -s -m 3 -o /dev/null 127.0.0.1:18415/health; then
  PYTHONPATH=$R/sam3src nohup setsid nice -n 5 env-sam/bin/python -u $TINYASTRAL_REPO/perception/sam3_srv.py --port 18415 --ckpt weights/sam3.pt > logs/sam3.log 2>&1 < /dev/null & echo $! > logs/sam3.pid
fi
if ! curl -s -m 3 -o /dev/null 127.0.0.1:18502/v1/models; then
  VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4 PATH=$R/env-llm/bin:$PATH nohup setsid nice -n 5 env-llm/bin/vllm serve weights/4b --served-model-name qwen --host 127.0.0.1 --port 18502 \
    --dtype bfloat16 --max-model-len 32768 --max-num-seqs 4 --gpu-memory-utilization 0.22 --kv-cache-memory-bytes 6G --attention-backend FLASH_ATTN --mm-encoder-attn-backend FLASH_ATTN --limit-mm-per-prompt '{"image":8}' > logs/vllm.log 2>&1 < /dev/null & echo $! > logs/vllm.pid
fi
