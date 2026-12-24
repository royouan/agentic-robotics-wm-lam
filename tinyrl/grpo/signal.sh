#!/bin/bash
# GRPO step 1, no training: 60 pairs x (1 at temperature 0 + 8 at temperature 1), 6 at a time as in the reproduction, resumable
# usage: signal.sh OUT      OUT/greedy, OUT/r0 .. OUT/r7
cd "$(dirname "$0")/../.."; O=$1; mkdir -p $O/_logs; export O
one() { d=$O/$1; f=$d/t$2_s$3; [ -f $f/result.json ] && return; [ $1 = greedy ] && unset ROLL_T || export ROLL_T=1.0
  tinyrl/grpo/run_fast.sh $d $2 $3 8502 > $O/_logs/$1_t$2_s$3.log 2>&1; [ -f $f/result.json ] || echo "NORESULT $1 t$2_s$3"; }
export -f one
python3 tinyrl/grpo/pairs.py | while read t s; do for r in greedy r0 r1 r2 r3 r4 r5 r6 r7; do echo $r $t $s; done; done | xargs -P 6 -L 1 bash -c 'one $0 $1 $2'
echo SIGNALDONE
