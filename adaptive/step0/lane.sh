#!/bin/bash
# step 0 pilot on one GPU, with its own servers.   usage: TA_ROOT=.. lane.sh LANE     touch $OUT/STOP ends it after the running episodes
# YIELD (see run_confirm.py) is BUSY unless set.
# Waits until the GPU has been quiet for 3 minutes. BUSY = pattern of other jobs that go first. ENV_SH = server settings, relative to TA_ROOT
HERE=$(cd "$(dirname "$0")" && pwd); L=${1:?usage: lane.sh LANE}; TA=${TA_ROOT:?set TA_ROOT}; R=${STAGE2_ROOT:-$TA}; export OUT=${OUT:-$R/runs/step0}; O=$OUT/servers; mkdir -p "$O"
exec 9> "$OUT/lane_$L.lock"; flock -n 9 || { echo "already running"; exit 1; }
echo "waiting for GPU $L $(date)"; n=0
while [ $n -lt 6 ]; do [ -f "$OUT/STOP" ] && { echo LANESTOP; exit 0; }
  if pgrep -u "$USER" -f "${BUSY:-fork_lane\.sh|swap_lane\.sh}" > /dev/null || [ "$(nvidia-smi -i $L --query-gpu=utilization.gpu --format=csv,noheader,nounits)" -gt 5 ] || [ "$(nvidia-smi -i $L --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 60000 ]; then n=0; else n=$((n + 1)); fi; sleep 30; done
cd "$TA" || exit 1; export LANE=$L; . "${ENV_SH:-tinyrl/grpo/env_grpo.sh}"; cd "$TA"; export CUDA_VISIBLE_DEVICES=$L; G=$HOME/y/guava9; PIDS=
down() { for p in $PIDS; do kill -- -$p 2>/dev/null; done; }; trap down EXIT; fail() { echo "LANEFAIL $* $(date)"; exit 1; }
Q=$((8670 + L * 10)); S=$((8294 + L * 10)); SAMS=; URLS=
for p in $Q $((Q + 1)) $S $((S + 1)) $((S + 2)); do (echo > /dev/tcp/127.0.0.1/$p) 2>/dev/null && fail "port $p is in use"; done
for p in $S $((S + 1)) $((S + 2)); do SAMS=$SAMS${SAMS:+,}$p
  OMP_NUM_THREADS=2 setsid $G/repo/.venv-sam3/bin/python -u repo_fast/perception/sam3_srv.py --port $p --ckpt $G/hf/hub/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt > "$O/sam-$p.log" 2>&1 < /dev/null 9>&- & PIDS="$PIDS $!"; done
C=$(dirname $(dirname $(ls $P/vv/lib/python*/site-packages/nvidia/cu*/bin/nvcc | head -1)))
serve() { VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4 VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_HOME=$C PATH=$P/vv/bin:$C/bin:$PATH setsid $P/vv/bin/vllm serve $2 --served-model-name qwen --host 127.0.0.1 --port $1 --dtype bfloat16 --max-model-len 32768 --max-num-seqs 16 --gpu-memory-utilization 0.2 --kv-cache-memory-bytes 10G --attention-backend FLASH_ATTN --mm-encoder-attn-backend FLASH_ATTN --limit-mm-per-prompt '{"image":8}' > "$O/vllm-$1.log" 2>&1 < /dev/null 9>&- & local p=$!; PIDS="$PIDS $p"
  for i in $(seq 200); do curl -s -m 3 -o /dev/null 127.0.0.1:$1/v1/models && return 0; kill -0 $p 2>/dev/null || return 1; sleep 3; done; return 1; }
for m in ${PLANNERS:-base4b ta4b}; do case $m in ta4b) w=4b;; base4b) w=base4b;; *) fail "unknown planner $m";; esac; serve $Q $W/$w || fail "server $m"; URLS=$URLS${URLS:+,}$m=http://127.0.0.1:$Q/v1; Q=$((Q + 1)); done
for p in ${SAMS//,/ }; do for i in $(seq 90); do curl -s -m 3 -o /dev/null 127.0.0.1:$p/health && break; [ $i = 90 ] && fail "SAM3 $p"; sleep 2; done; done
if [ -z "$PAR" ]; then PAR=$(( ($(nvidia-smi -i $L --query-gpu=memory.free --format=csv,noheader,nounits) - 8000) / 18000 )); [ $PAR -gt 7 ] && PAR=7; fi; [ "$PAR" -lt 1 ] && fail "too little memory"
. bench/tools/env_rt.sh; export CUDA_VISIBLE_DEVICES=$L SAMS URLS PAR YIELD="${YIELD-$BUSY}" TA_REPO=$R/bench/repo TINYASTRAL_OUT=$R/runs FORK_SEEDS=$R/runs/fork_dev_seeds
echo "lane $L up, $PAR episodes at a time, $URLS $(date)"; $PY "$HERE/run_confirm.py" 9>&-; echo "LANEDONE $L $(date)"
