#!/bin/bash
# layer reuse, two questions, one job at a time. resumable. usage: loopB.sh
#  1) no training: repeated copies at strength G (g25 = 0.25). 50 tasks, state 4.  2) trained: copies start at strength 0 (= the original model), LoRA on the model's own successes, against the same training without copies.
. "$(dirname "$0")/env_grpo.sh"; cd $T; export TA_PORT0=8520; R=runs/loopB; mkdir -p $R/adapters $R/adapters_ck weights/loop; PY=trainenv/bin/python; SP=
C=$(dirname $(dirname $(ls $P/vv/lib/python*/site-packages/nvidia/cu*/bin/nvcc | head -1)))
serve() { VLLM_ALLOW_RUNTIME_LORA_UPDATING=True VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4 VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_HOME=$C PATH=$P/vv/bin:$C/bin:$PATH setsid $P/vv/bin/vllm serve $1 --served-model-name qwen --host 127.0.0.1 --port 8520 --dtype bfloat16 --max-model-len 32768 --max-num-seqs 16 --gpu-memory-utilization 0.25 --kv-cache-memory-bytes 12G --attention-backend FLASH_ATTN --mm-encoder-attn-backend FLASH_ATTN --limit-mm-per-prompt '{"image":8}' ${@:3} > logs/loopB-$2.log 2>&1 < /dev/null & SP=$!
  for i in $(seq 300); do curl -s -m 3 -o /dev/null 127.0.0.1:8520/v1/models && return 0; kill -0 $SP 2>/dev/null || return 1; sleep 2; done; return 1; }
down() { [ -n "$SP" ] && kill -- -$SP 2>/dev/null; for i in $(seq 40); do curl -s -m 2 -o /dev/null 127.0.0.1:8520/v1/models || break; sleep 1; done; sleep 5; SP=; }
trap down EXIT
mk() { [ $1 = orig ] && { echo $W/4b; return; }; local n=${1%g*} g=${1#*g}; IFS='-x' read a b r <<< "$n"; [ -f $W/loop/$1/model.safetensors.index.json ] || $P/vv/bin/python tinyrl/mkloop.py $W/4b $W/loop/$1 $a $b $r $(python3 -c "print($g/100)") >&2 || return 1; echo $W/loop/$1; }
up() { local m; m=$(mk $1) || { echo "MKFAIL $1"; return 1; }; serve $m $1 ${@:2} || { down; serve $m $1 ${@:2}; } || { echo "SERVEFAIL $1"; down; return 1; }; }
ev() { python3 -u tinyrl/grpo/loop.py eval loopB --par 12 "$@"; }
echo "LOOPB start $(date)"
for v in orig 8-12x2g25 12-16x2g25 16-20x2g25 20-24x2g25 12-20x2g25 12-16x2g50 12-16x2g100; do
  [ -f $R/$v.done ] || { up $v && ev --model base --states 4 --tstep 3 --tag _$v && touch $R/$v.done; down; }; done
python3 tinyrl/grpo/loopB_pick.py | tee $R/scan.txt; echo "LOOPBSCAN $(date)"
S=$(awk '/^BLOCK/{print $2}' $R/scan.txt); [ -n "$S" ] || { echo LOOPBPICKFAIL; exit 1; }
python3 - <<'P'
import json, os, sys; sys.path.insert(0, "tinyrl/grpo"); from pairs import P
json.dump([[f"{os.getcwd()}/runs/pilot1n_sig/r{i}/t{t}_s{s}" for i in range(8)] for t, s in P], open("runs/loopB/groups.json", "w"))
P
sft() { USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TRITON_CACHE_DIR=$T/tmp/triton TMPDIR=$T/tmp $PY tinyrl/grpo/train_sft.py --groups $R/groups.json --base $1 --out $2 "${@:3}"; }
G0=$(mk ${S}g0) || { echo MKFAIL; exit 1; }
[ -f $R/smoke.ok ] || { sft $G0 $R/adapters_ck/smoke --smoke 2 --epochs 1 > logs/loopB_smoke.txt 2>&1 && touch $R/smoke.ok || { echo "SFTSMOKEFAIL"; tail -3 logs/loopB_smoke.txt; exit 1; }; }
for x in sd:$W/4b sdloop:$G0; do n=${x%%:*}; [ -f $R/adapters/$n/info.json ] || { sft ${x#*:} $R/adapters/$n > logs/loopB_$n.txt 2>&1 || { echo "SFTFAIL $n"; tail -3 logs/loopB_$n.txt; exit 1; }; }; echo "SFT $n $(tail -1 logs/loopB_$n.txt)"; done
[ -f $R/adapters/zero/adapter_model.safetensors ] || $PY - <<'P'
import os, shutil, torch; from safetensors.torch import load_file, save_file
A = "runs/loopB/adapters/"; os.makedirs(A + "zero", exist_ok=True); shutil.copy(A + "sd/adapter_config.json", A + "zero/")
save_file({k: torch.zeros_like(v) for k, v in load_file(A + "sd/adapter_model.safetensors").items()}, A + "zero/adapter_model.safetensors", metadata={"format": "pt"})
P
L="--enable-lora --max-lora-rank 16 --max-loras 4"
up orig $L && { ev --model zero --states 2 3; ev --model sd --states 2 3; }; down
up ${S}g0 $L && ev --model sdloop --states 2 3; down
python3 tinyrl/grpo/loopB_pick.py final | tee $R/final.txt; echo "LOOPBDONE $(date)"
