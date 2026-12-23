#!/bin/bash
# labelled steps: 4 tasks x still/drift x 8 seeds + earth x 4 seeds   (JOBS = episodes in parallel)
. "$(dirname "$0")/env.sh"; cd $T
job() { c=$1; name=$c; [ $c = 0 ] && name=earth; MICROG=$c MICROG_TOOLS=1 scripts/run_ep.sh $T/runs/wm/$name $2 3000 $4 $3 > logs/wm_${name}_$2_$3.log 2>&1; }
export -f job
TASKS="can_in_bin cube_stack_reverse apple_juice_order tomato_near_potato"
{ for o in 0 4; do for t in $TASKS; do for c in still drift; do echo "$c $t $o 4"; done; done; done
  for t in $TASKS; do echo "0 $t 0 4"; done; } | xargs -P ${JOBS:-3} -L 1 bash -c 'job $0 $1 $2 $3'
