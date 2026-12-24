#!/bin/bash
# repeated self-exploration: the 4B tries training states, learns from its own successes, tries again. resumable. usage: climb.sh
. "$(dirname "$0")/env_grpo.sh"; cd $T; R=runs/climb; mkdir -p $R/adapters; echo "CLIMB start $(date)"
[ -f runs/loopB/adapters/sd/info.json ] || { echo "CLIMBSKIP: the small version did not train"; exit 1; }
[ -d $R/adapters/zero ] || cp -r runs/loopB/adapters/zero $R/adapters/zero
col() { python3 -u tinyrl/grpo/loop.py signal climb_c$1 --greedy 0 --G 4 --par 12 --model $2 --pairs $R/$3 --tag "$4"; }
for k in 1 2; do [ $k = 1 ] && m=base || m=c1
  if [ $m != base ]; then mkdir -p runs/climb_c$k/adapters; ln -sfn $T/$R/adapters/$m runs/climb_c$k/adapters/$m; fi
  [ -f $R/pairs$k.json ] || python3 tinyrl/grpo/climb.py pairs $k || exit 1
  col $k $m pairs$k.json "" || exit 1
  [ -f $R/hard$k.json ] || python3 tinyrl/grpo/climb.py hard $k || exit 1
  col $k $m hard$k.json x || exit 1
  python3 tinyrl/grpo/climb.py groups $k || exit 1
  [ -f $R/adapters/c$k/info.json ] || USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TRITON_CACHE_DIR=$T/tmp/triton TMPDIR=$T/tmp trainenv/bin/python tinyrl/grpo/train_sft.py --groups $R/groups$k.json --base $W/4b --out $R/adapters/c$k --per 3 --easy 1 --epochs 1 --lr 3e-4 --chk /pilot1n_sig/ > logs/climb_c$k.txt 2>&1 || { echo "CLIMBTRAINFAIL $k"; tail -3 logs/climb_c$k.txt; exit 1; }
  echo "CLIMB round $k $(tail -1 logs/climb_c$k.txt) $(date)"; done
ev() { python3 -u tinyrl/grpo/loop.py eval climb --par 12 --states 2 3 --model $1 --tag $2; }
ev zero _1; ev c1 _1; ev c2 _1; ev c2 _2; ev zero _2
python3 tinyrl/grpo/climb.py table | tee $R/final.txt; echo "CLIMBDONE $(date)"
