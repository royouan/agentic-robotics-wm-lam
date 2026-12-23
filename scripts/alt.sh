#!/bin/bash
# alternative actions from failed states, on the episodes of collect.sh   (JOBS = processes in parallel)
. "$(dirname "$0")/env.sh"; cd $T; mkdir -p runs/alt
alt() { c=$1; m=$c; [ $c = earth ] && m=0; [ $3 = a ] && g='k00[0-3]*' || g='k00[4-7]*'
  MICROG=$m MICROG_TOOLS=1 scripts/run_alt.sh $T/runs/wm/$c $2 $T/runs/alt/$1_$2_$3.jsonl 2 "$g" > logs/alt_$1_$2_$3.log 2>&1; }
export -f alt
for t in can_in_bin cube_stack_reverse apple_juice_order tomato_near_potato; do for c in drift still earth; do for h in a b; do echo "$c $t $h"; done; done; done | xargs -P ${JOBS:-6} -L 1 bash -c 'alt $0 $1 $2'
