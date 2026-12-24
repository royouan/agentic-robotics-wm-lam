#!/bin/bash
# start vLLM and SAM3 of one lane. usage: LANE=0 up.sh
. "$(dirname "$0")/env_grpo.sh"; cd $T
bash tinyrl/grpo/servers_lora.sh
(echo > /dev/tcp/127.0.0.1/$SAM_PORT) 2>/dev/null || { OMP_NUM_THREADS=2 nohup setsid $P/sam/bin/python -u repo_fast/perception/sam3_srv.py --port $SAM_PORT --ckpt $W/sam3.pt > logs/sam3-$SAM_PORT.log 2>&1 < /dev/null & echo $! > logs/sam3-$SAM_PORT.pid; }
