#!/bin/bash
# step 2, LIBERO-90: no hint / whole successful attempt / one next call, same states, same scene, same server, same time. resumable. usage: LANE=1 hint90.sh
. "$(dirname "$0")/env_grpo.sh"; cd $T; H=runs/hint90; [ -f $H/pairs.json ] || python3 tinyrl/grpo/hint.py build runs/l90_sig $H || exit 1
[ -d repo_hint90 ] || { cp -r repo_l90 repo_hint90.tmp && python3 tinyrl/grpo/patch_hint.py repo_hint90.tmp/harness/single_arm/planner.py && python3 tinyrl/grpo/patch_next.py repo_hint90.tmp && mv repo_hint90.tmp repo_hint90; } || exit 1
export REPO_DIR=$T/repo_hint90 SCENE_SEED=1; unset HINT_DIR HINT_STEP_DIR; bash tinyrl/grpo/up.sh; for i in $(seq 200); do curl -s -m 3 -o /dev/null 127.0.0.1:$TA_PORT0/v1/models && break; sleep 3; done
run() { python3 -u tinyrl/grpo/loop.py signal $1 --greedy 0 --G 4 --par 7 --pairs $H/pairs.json; }
run h90_off & a=$!; HINT_DIR=$T/$H/txt run h90_full & b=$!; HINT_STEP_DIR=$T/$H/txt run h90_next & c=$!; wait $a; wait $b; wait $c
for v in full next; do echo "$v: $(python3 tinyrl/grpo/hint.py table runs/h90_$v runs/h90_off)"; done | tee $H/final.txt; echo "HINT90DONE $(date)"
