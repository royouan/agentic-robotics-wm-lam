# ROOT holds repo/ guava/ weights/ runs/ logs/; ENVS holds the Python environments (vv = vLLM, guava/.venv, guava/.venv-sam3, mesa)
export T=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd) P=${ENVS:-$HOME/envs}
export W=${WEIGHTS:-$T/weights} LOCAL=${LOCAL:-/tmp/microg_$USER}; mkdir -p $LOCAL $T/logs $T/runs
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$LOCAL
