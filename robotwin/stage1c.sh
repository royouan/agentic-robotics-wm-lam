#!/bin/bash
# B200 container: RoboTwin-50 stage 1 on one GPU. usage: LANE=0 stage1b.sh EPISODES PAR [TASKS]      e.g. stage1b.sh 1 12. the H200 takes episode 0, every model runs on both machines. resumable
LANE=${LANE:-0}; . $HOME/y/microg/nhn/grpo/env_grpo.sh; cd $T; exec 3> runs/rt1_$LANE.lock; flock -w 600 3 || { echo "RT1FAIL lock"; exit 1; }; for i in $(seq 90); do [ $(nvidia-smi -i $LANE --query-gpu=memory.used --format=csv,noheader,nounits) -lt 5000 ] && break; sleep 2; done;      # the previous batch may still be shutting its servers down
 B=$T/bench; L=logs; G=$HOME/y/guava9; EP=$1; PAR=$2; Q=$((8528 + LANE * 20)); Q1=$((Q + 1)); Q2=$((Q + 2))      # own ports per GPU
PIDS=; down() { for p in $PIDS; do kill -- -$p 2>/dev/null; done; }; fail() { down; echo "RT1FAIL $* $(date)"; exit 1; }; trap down EXIT
SAMS=; for p in $((8134 + LANE * 10)) $((8135 + LANE * 10)) $((8136 + LANE * 10)); do SAMS=$SAMS${SAMS:+,}$p; (echo > /dev/tcp/127.0.0.1/$p) 2>/dev/null || { OMP_NUM_THREADS=2 setsid $G/repo/.venv-sam3/bin/python -u repo_fast/perception/sam3_srv.py --port $p --ckpt $G/hf/hub/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt > logs/sam3-$p.log 2>&1 < /dev/null 3>&- & PIDS="$PIDS $!"; }; done; export SAMS
C=$(dirname $(dirname $(ls $P/vv/lib/python*/site-packages/nvidia/cu*/bin/nvcc | head -1))); up() { curl -s -m 3 -o /dev/null 127.0.0.1:$1/v1/models; }
want() { [ -z "$ONLY" ] || [[ " $ONLY " = *" $1 "* ]]; }      # ONLY="ta4b g90_s0": just these models
serve() { up $1 && return; VLLM_ALLOW_RUNTIME_LORA_UPDATING=True VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4 VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_HOME=$C PATH=$P/vv/bin:$C/bin:$PATH setsid $P/vv/bin/vllm serve $2 --served-model-name qwen --host 127.0.0.1 --port $1 --dtype bfloat16 --max-model-len 32768 --max-num-seqs 16 --gpu-memory-utilization $4 --kv-cache-memory-bytes $3 --attention-backend FLASH_ATTN --mm-encoder-attn-backend FLASH_ATTN --limit-mm-per-prompt '{"image":8}' --enable-lora --max-lora-rank 16 --max-loras $5 > logs/vllm-$1.log 2>&1 < /dev/null  &
  PIDS="$PIDS $!"; local p=$!; for i in $(seq 200); do up $1 && return; kill -0 $p 2>/dev/null || return 1; sleep 3; done; return 1; }
lora() { [ -f $3/adapter_model.safetensors ] || { echo "no file for $2"; return 1; }; curl -s -m 120 -X POST 127.0.0.1:$1/v1/load_lora_adapter -H 'Content-Type: application/json' -d "{\"lora_name\": \"$2\", \"lora_path\": \"$3\"}" | cut -c1-120; echo; curl -s -m 5 127.0.0.1:$1/v1/models | grep -q "\"$2\""; }
serve $Q $W/4b 12G 0.25 9 || fail "server 4b"; want base4b && { serve $Q1 $W/base4b 6G 0.2 1 || echo "RT1SKIP server base4b"; }; want sftloop && { serve $Q2 $W/loop/16-20x2g0 6G 0.2 1 || echo "RT1SKIP server loop"; }
M=; add() { want $1 || return 0; lora $2 $1 $T/runs/$3 && M="$M $1=$2:$1" || echo "RT1SKIP $1"; }
add ta4b $Q zero90/adapters/zero; for s in 0 1 2; do add g90_s$s $Q g90_s$s/adapters/r8; done; add foc90 $Q foc90/adapters/r4; add var_s0 $Q var_s0/adapters/r8; add pro16 $Q pilot1n/adapters/r8; add profoc $Q focus16/adapters/r8; add sft $Q loopB/adapters/sd; add sftloop $Q2 loopB/adapters/sdloop
add base4b $Q1 zero90/adapters/zero      # a LoRA of zeros on the untrained model: same serving path, same weights
for p in ${SAMS//,/ }; do for i in $(seq 60); do curl -s -m 3 -o /dev/null 127.0.0.1:$p/health && break; sleep 2; done; done
echo "models:$M"; nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.free --format=csv,noheader; echo "$PAR episodes at a time $(date)"
( . $B/tools/env_rt.sh; export CUDA_VISIBLE_DEVICES=$LANE; $PY $B/tools/rt.py run --models $M --episodes $EP --par $PAR ${3:+--tasks $3}; $PY $B/tools/rt.py table ) 3>&-
echo "RT1DONE $(date)"
