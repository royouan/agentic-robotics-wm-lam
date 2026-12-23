#!/bin/bash
# usage: run_ep.sh OUT TASK SEED_BASE N [OFFSET]   (env: MICROG, MICROG_TOOLS, MODEL, URL)
. "$(dirname "$0")/env.sh"; cd $T/guava
export FAST_OBS=${FAST_OBS:-1} GUAVA_REPO=$T/guava MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa EGL_PLATFORM=surfaceless LP_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR=$LOCAL/numba \
  LD_LIBRARY_PATH=$P/mesa/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH PYTHONPATH=$T/guava:$T/guava/third_party/robosuite PATH=$P/guava/.venv/bin:$PATH
python -u $T/repo/harness/run.py guava --gen default --sam3 http://127.0.0.1:8414 --task $2 --seed-base $3 --episodes $4 \
  --offset ${5:-0} --out $1 --model ${MODEL:-qwen} --url ${URL:-http://127.0.0.1:8502/v1} --thinking 1
