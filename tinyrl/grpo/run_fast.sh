#!/bin/bash
# usage: run_fast.sh OUTDIR TASK SEED [PORT]   one LIBERO-PRO episode, paper settings
. "$(dirname "$0")/../env.sh"; L=$T/libero; mkdir -p $1; O=$(cd $1; pwd); cd ${REPO_DIR:-$T/repo_fast}
export FAST_OBS=${FAST_OBS:-1} GUAVA_REPO=$T/guava MOTORMIND_REPO=$L/motormind ROBODAWN_REPO=$L/RoboDawn LIBERO_SAM3_URL=http://127.0.0.1:$SAM_PORT TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
  MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=$LANE LP_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR=$LOCAL/numba_libero PYTHONUNBUFFERED=1 MPLCONFIGDIR=$LOCAL/mpl \
  PYTHONPATH=$L/LIBERO
unset LIBERO_CONFIG_PATH MICROG MICROG_TOOLS
exec $L/venv/bin/python -u harness/run.py libero --gen default --task $2 --seed $3 --out $O --url http://127.0.0.1:${4:-8502}/v1 --model ${MODEL:-qwen} --thinking 1 --xml-calls 1
