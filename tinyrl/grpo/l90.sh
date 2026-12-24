#!/bin/bash
# step 1: original 4B, 4 tries on 180 LIBERO-90 training states, one fixed scene per state. resumable. usage: LANE=1 l90.sh
. "$(dirname "$0")/env_grpo.sh"; cd $T; export REPO_DIR=$T/repo_l90 SCENE_SEED=1; [ -d $REPO_DIR ] || { echo "L90STOP: repo_l90 is missing"; exit 1; }
bash tinyrl/grpo/up.sh; for i in $(seq 200); do curl -s -m 3 -o /dev/null 127.0.0.1:$TA_PORT0/v1/models && break; sleep 3; done
[ -f runs/l90/pairs.json ] || python3 tinyrl/grpo/l90.py pairs runs/l90/pairs.json
python3 -u tinyrl/grpo/loop.py signal l90_sig --greedy 0 --G 4 --par ${PAR:-22} --pairs runs/l90/pairs.json || exit 1
python3 tinyrl/grpo/l90.py table runs/l90_sig | tee runs/l90/step1.txt; echo "L90DONE $(date)"
