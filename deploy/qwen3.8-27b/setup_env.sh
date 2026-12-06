#!/bin/bash
# env3 for Qwen3.8-27B-FP8: vLLM 0.32.0 built for CUDA 12.9 (works with driver 550 / CUDA 12.4).
set -e
ROOT=${ROOT:-$HOME/bigdata_final}
cd "$ROOT"
export HF_HOME=$ROOT/hf

env/bin/python -m venv env3                     # Python 3.12 from the Qwen3-8B env
cp env/lib/python3.12/site-packages/sitecustomize.py env3/lib/python3.12/site-packages/ 2>/dev/null || true   # GPU 0 guard
env3/bin/pip install -q -U pip
env3/bin/pip install -q \
  https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl \
  pandas pyarrow \
  --extra-index-url https://download.pytorch.org/whl/cu129
env3/bin/pip uninstall -y torchcodec            # needs libnvrtc.so.13 (CUDA 13); not used for text
CUDA_VISIBLE_DEVICES=1 env3/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available())"
env3/bin/hf download Qwen/Qwen3.8-27B-FP8 --quiet
