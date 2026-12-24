#!/bin/bash
# focused GRPO: 16 fixed tasks, new states every round, otherwise the same settings as pilot1n. usage: focus.sh train|eval1|eval2   resumable
. "$(dirname "$0")/env_grpo.sh"; cd $T; R=runs/focus16; A=$R/adapters; mkdir -p $A
[ -f $R/tasks.json ] || python3 tinyrl/grpo/focus_pick.py runs/pilot1n_sig $R/tasks.json | tee $R/pick.txt; [ -f $R/tasks.json ] || { echo "FOCUSPICKFAIL"; exit 1; }
ev() { python3 -u tinyrl/grpo/loop.py eval focus16 --model $1 --tag $2 --par 12 "${@:3}"; }
H="--tasks $R/tasks.json --states 4 5 6 7 8 9"          # 96 episodes at states never trained on; 40-49 are kept for the final test
if [ $1 = train ]; then exec python3 -u tinyrl/grpo/loop.py train focus16 --tasks $R/tasks.json --rounds 8 --lr 3e-4 --steps 2 --seed 0 --ranks 1 --par 12; fi
[ -f $A/r8/adapter_model.safetensors ] || { echo "FOCUSEVALSKIP"; exit 1; }
[ -f $A/zero/adapter_model.safetensors ] || trainenv/bin/python - <<'P'
import os, shutil, torch; from safetensors.torch import load_file, save_file
A = "runs/focus16/adapters/"; os.makedirs(A + "zero", exist_ok=True); shutil.copy(A + "r8/adapter_config.json", A + "zero/")
save_file({k: torch.zeros_like(v) for k, v in load_file(A + "r8/adapter_model.safetensors").items()}, A + "zero/adapter_model.safetensors", metadata={"format": "pt"})
P
if [ $1 = eval1 ]; then ev zero _held1 $H; ev r8 _held1 $H; ev r8 _val1 --states 2 3        # val: all 150 tasks, against pilot1n's zero_1
else ev r8 _held2 $H; ev zero _held2 $H; ev r8 _val2 --states 2 3; fi
echo "FOCUS $1 DONE $(date)"
