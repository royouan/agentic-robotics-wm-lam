#!/bin/bash
# run.sh OUT TASK [extra run_robolab.py arguments]
D=$(cd "$(dirname "$0")" && pwd); . $D/env.sh; cd $R/RoboLab; O=$1; T=$2; shift 2
F=$(nvidia-smi -i $G --query-gpu=memory.free --format=csv,noheader,nounits); [ $F -gt 15000 ] || { echo "GPU $G: only $F MiB free"; exit 1; }
exec nice -n 10 .venv/bin/python $D/run_robolab.py --task $T --out $O $SIM_ARGS --kit_args="$KIT_ARGS" "$@"
