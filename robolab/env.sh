# RoboLab + TinyAstral on one GPU (set G to choose the GPU)
export R=${R:-$HOME/robolab_ws} G=${G:-4}
export TINYASTRAL_REPO=$R/tinyastral/repo CUDA_VISIBLE_DEVICES=$G OMNI_KIT_ACCEPT_EULA=Y OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$R/RoboLab:$R/extra
export SIM_ARGS="--headless --device cuda:0"
export KIT_ARGS="--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/activeGpu=$G"
