#!/bin/bash
# RoboTwin 2.0 at the paper's commit, everything below $BW (nothing installed into the system). usage: setup.sh code|env|curobo|assets      each part resumable, ends with "PART ok"
set -eu; export BW=${TA_ROOT:-$HOME/y/microg}/bench; mkdir -p $BW/{src,logs,tmp,cache}; cd $BW
export MAMBA_ROOT_PREFIX=$BW/mamba UV_CACHE_DIR=$BW/cache/uv TMPDIR=$BW/tmp PYTHONNOUSERSITE=1; M=$BW/mamba/micromamba; E=$BW/env_rt; UV=uv; RD=$BW/src/RoboDawn; RT=$RD/RoboTwin
get() { [ "$(git -C $1 rev-parse HEAD 2>/dev/null)" = $3 ] && return; mkdir -p $1; [ -d $1/.git ] || { rm -f $1/.git; git init -q $1; }; git -C $1 fetch -q --depth 1 $2 $3 && git -C $1 -c advice.detachedHead=false checkout -q -f FETCH_HEAD; }
exec 9> $BW/setup_$1.lock; flock -n 9 || { echo "already running"; exit 1; }
case $1 in
code) get $RD https://github.com/Hugo-AGI/RoboDawn.git 9247f366cd31f278e10f2fbe5fe8469b5f1b5b94; get $RT https://github.com/RoboTwin-Platform/RoboTwin.git 96c1feab536306b50c26af200044fcdf126e8904
  [ -d $BW/repo ] || { git clone -q https://github.com/Garfield-kh/TinyAstral.git $BW/repo.tmp && git -C $BW/repo.tmp -c advice.detachedHead=false checkout -q 8ed991afdcd9896442d03568a4453a5f0ad39f28 && mv $BW/repo.tmp $BW/repo; }
  [ -d $RT/envs/curobo ] || git clone -q --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git $RT/envs/curobo;;
env) mkdir -p mamba; [ -x $M ] || { curl -sL https://github.com/mamba-org/micromamba-releases/releases/download/2.3.0-1/micromamba-linux-64 -o $M.new && chmod +x $M.new && mv $M.new $M; }
  [ -x $E/bin/python ] || $M create -y -q -p $E -c conda-forge python=3.10 pip gxx_linux-64=11 cuda-nvcc=12.8 cuda-cudart-dev=12.8 cuda-version=12.8 ninja
  $UV pip install -q --python $E/bin/python --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1 torchvision==0.22.1
  $UV pip install -q --python $E/bin/python numpy==1.26.4 opencv-python-headless==4.10.0.84 transforms3d==0.4.2 sapien==3.0.0b1 scipy==1.15.3 mplib==0.2.1 toppra gymnasium==0.29.1 trimesh==4.4.3 open3d==0.18.0 imageio==2.34.2 "pydantic>=2.5" "PyYAML>=6" zarr "h5py>=3.8" pillow requests rich termcolor av matplotlib setuptools==69.5.1 wheel openai
  P=$E/lib/python3.10/site-packages; sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' $P/sapien/wrapper/urdf_loader.py; sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' $P/mplib/planner.py      # both edits are RoboTwin's own
  $E/bin/python -c "import sapien, mplib, torch, toppra, open3d; print('sapien', sapien.__version__, 'torch', torch.__version__)";;
curobo) export PATH=$E/bin:$PATH CUDA_HOME=$E CONDA_PREFIX=$E CC=$E/bin/x86_64-conda-linux-gnu-gcc CXX=$E/bin/x86_64-conda-linux-gnu-g++ TORCH_CUDA_ARCH_LIST=10.0 MAX_JOBS=12 SETUPTOOLS_SCM_PRETEND_VERSION=0.7.8; [ -e $E/include/cuda_runtime.h ] || export CPATH=$E/targets/x86_64-linux/include LIBRARY_PATH=$E/targets/x86_64-linux/lib
  $UV pip install -q --python $E/bin/python setuptools_scm warp-lang==1.12.0 numpy-quaternion yourdfpy "importlib_resources" networkx "numpy==1.26.4" scipy==1.15.3 trimesh==4.4.3
  cd $RT/envs/curobo && $E/bin/python -m pip install -q -e . --no-build-isolation --no-deps && $E/bin/python -c "import torch, curobo.curobolib.kinematics_fused_cu, curobo.curobolib.geom_cu, curobo; print('curobo', curobo.__version__)";;
assets) cd $RT/assets; r=$(curl -sL https://huggingface.co/api/datasets/TianxingChen/RoboTwin2.0 | python3 -c "import json,sys; print(json.load(sys.stdin)['sha'])"); curl -sL "https://huggingface.co/api/datasets/TianxingChen/RoboTwin2.0/tree/$r" > $BW/tmp/rt_tree.json
  one() { f=$1.zip; [ -e .ok_$1 ] && return; read size sum < <(python3 -c "import json,sys; f=[x for x in json.load(open('$BW/tmp/rt_tree.json')) if x['path']=='$f'][0]; print(f['size'], f['lfs']['oid'])")
    for i in 1 2 3 4 5 6; do [ "$(stat -c %s $f 2>/dev/null)" = $size ] && break; curl -sL -C - --speed-limit 100000 --speed-time 60 -o $f https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/resolve/$r/$f || true; done
    [ "$(sha256sum $f | cut -d' ' -f1)" = $sum ] || { echo "BAD sum $f"; return 1; }; unzip -q -o $f && touch .ok_$1 && rm -f $f && echo "$1 ready $(date +%H:%M:%S)"; }
  one embodiments; one objects; one background_texture; (cd $RT && $E/bin/python scripts/update_embodiment_config_path.py); du -sh .;;      # the path step is part of RoboTwin's _download_assets.sh
esac
echo "PART ok $1 $(date)"
