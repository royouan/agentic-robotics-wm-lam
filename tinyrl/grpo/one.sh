#!/bin/bash
# usage: one.sh OUT TASK SEED GPU   one LIBERO-PRO episode, paper settings, CPU rendering; model name from $MODEL
exec bash "$TA_ROOT/tinyrl/grpo/run_fast.sh" "$1" "$2" "$3" $((TA_PORT0 + $4))
