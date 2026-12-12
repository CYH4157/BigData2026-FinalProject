#!/bin/bash
# Build a runnable AlphaFree for the Steam 2025 data.
#   1. clone the official AlphaFree at the commit our patch was made against
#   2. apply our changes (alphafree_steam2025.patch)
#   3. copy in the Steam 2025 config, data and run scripts (overlay/)
#   4. create a Python 3.9 conda env and compile the C++ evaluator
#
# Usage: bash alphafree/setup.sh [target_dir]      (default: ./AlphaFree)
# Needs git, conda (miniconda is fine; set CONDA_BASE if conda is not on PATH) and gcc. The env goes to <target_dir>/env_alphafree.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
T=${1:-AlphaFree}

git clone https://github.com/Minseojeonn/AlphaFree.git "$T"
cd "$T"
git checkout -q e838222
git apply --whitespace=nowarn "$HERE/alphafree_steam2025.patch"
cp -r "$HERE/overlay/." .
cp "$HERE/run_steam2025.sh" "$HERE/run_seeds.sh" .

CONDA_BASE=${CONDA_BASE:-$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")}
source "$CONDA_BASE/etc/profile.d/conda.sh"
# conda-forge only, so the Anaconda default channels' terms of service are not needed
conda create -y -p ./env_alphafree -c conda-forge --override-channels python=3.9
conda activate ./env_alphafree
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install "numpy<2" "pandas<2.3" scipy scikit-learn "Cython<3.1" reckit pyyaml tqdm pyarrow gdown \
    matplotlib "transformers==4.45.2" "accelerate<1.1" setproctitle
(cd models/base && python setup.py build_ext --inplace)
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "Setup done: cd $T && bash run_steam2025.sh"
