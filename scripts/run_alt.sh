#!/bin/bash
# usage: run_alt.sh SRC TASK OUT [MAX] [GLOB]  (single-threaded rendering: the process is forked)
. "$(dirname "$0")/env.sh"; cd $T/guava
export FAST_OBS=${FAST_OBS:-1} GUAVA_REPO=$T/guava MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa EGL_PLATFORM=surfaceless LP_NUM_THREADS=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR=$LOCAL/numba \
  LD_LIBRARY_PATH=$P/mesa/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH PYTHONPATH=$T/guava:$T/guava/third_party/robosuite PATH=$P/guava/.venv/bin:$PATH
exec python -u $T/scripts/altact.py "$@"
