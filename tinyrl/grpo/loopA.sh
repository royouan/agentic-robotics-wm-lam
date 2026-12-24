#!/bin/bash
# layer repetition on LIBERO-PRO, one model at a time (each alone on the GPU, 12 episodes at once). usage: loopA.sh   resumable
. "$(dirname "$0")/env_grpo.sh"; cd $T; export TA_PORT0=8520; mkdir -p runs/loopA/scan weights/loop; PY=$P/vv/bin/python
C=$(dirname $(dirname $(ls $P/vv/lib/python*/site-packages/nvidia/cu*/bin/nvcc | head -1)))
serve() { VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4 VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_HOME=$C PATH=$P/vv/bin:$C/bin:$PATH setsid $P/vv/bin/vllm serve $1 --served-model-name qwen --host 127.0.0.1 --port 8520 --dtype bfloat16 --max-model-len 32768 --max-num-seqs 16 --gpu-memory-utilization 0.25 --kv-cache-memory-bytes 12G --attention-backend FLASH_ATTN --mm-encoder-attn-backend FLASH_ATTN --limit-mm-per-prompt '{"image":8}' > logs/loopA-$2.log 2>&1 < /dev/null & SP=$!; echo $SP > logs/loopA-serve.pid
  for i in $(seq 200); do curl -s -m 3 -o /dev/null 127.0.0.1:8520/v1/models && return 0; kill -0 $SP 2>/dev/null || return 1; sleep 2; done; return 1; }
down() { [ -n "$SP" ] && kill -- -$SP 2>/dev/null; for i in $(seq 40); do curl -s -m 2 -o /dev/null 127.0.0.1:8520/v1/models || break; sleep 1; done; sleep 5; SP=; }
trap down EXIT
path() { [ $1 = orig ] && echo $W/4b || echo $W/loop/$1; }
mk() { [ $1 = orig ] && return; IFS='-x' read a b r <<< "$1"; [ -f $W/loop/$1/model.safetensors.index.json ] || $PY tinyrl/mkloop.py $W/4b $W/loop/$1 $a $b $r; }
run() { # MODEL "eval arguments" TAG
  mk $1 && { serve $(path $1) $1 || { down; serve $(path $1) $1; }; } || { echo "SERVEFAIL $1"; down; return 1; }
  if [ $4 = scan ]; then [ "$(cat runs/loop/$1.jsonl 2>/dev/null | wc -l)" = 773 ] && cp runs/loop/$1.jsonl runs/loopA/scan/ || python3 tinyrl/loopscan.py runs/loopA/scan/$1.jsonl http://127.0.0.1:8520/v1; fi
  python3 -u tinyrl/grpo/loop.py eval loopA --model base $2 --tag $3 --par 12; down; }
echo "LOOPA start $(date)"
cp runs/loop/base.jsonl runs/loopA/scan/orig.jsonl
for v in orig 8-12x2 12-16x2 16-20x2 20-24x2 12-20x2 12-16x3 4-8x2 24-28x2; do run $v "--states 2 --tstep 3" _$v scan; done
python3 tinyrl/grpo/loop_pick.py runs/loopA runs/loopA/scan | tee runs/loopA/stageA.txt; echo "LOOPADONE $(date)"
TOP=$(awk '/^TOP2/{print $2, $3}' runs/loopA/stageA.txt)                    # stage A2: top 2 and the original, 150 tasks at state 3
for v in orig $TOP; do run $v "--states 3" _val_$v no; done
python3 tinyrl/grpo/loop_pick.py runs/loopA runs/loopA/scan | tee runs/loopA/stageA2.txt; V=$(awk '/^PICK/{print $2}' runs/loopA/stageA2.txt)
if grep -q " above_original" runs/loopA/stageA2.txt; then                   # stage B: official 300, original and pick
  run orig "--states 0 1" _B_orig no; run $V "--states 0 1" _B_pick no; echo "LOOPBDONE pick $V $(date)"
else echo "LOOPB skipped: no candidate beat the original"; fi
