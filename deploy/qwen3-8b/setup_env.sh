#!/bin/bash
# Build the conda env for Qwen3-8B (vLLM 0.11.0) and download the models.
set -e
ROOT=${ROOT:-$HOME/bigdata_final}
CONDA=${CONDA:-$HOME/miniconda3/bin/conda}
E=$ROOT/env
export HF_HOME=$ROOT/hf
mkdir -p "$ROOT" "$HF_HOME"

$CONDA create -y -q -p "$E" --override-channels -c conda-forge python=3.12 pip
"$E/bin/pip" install -q "vllm==0.11.0" sentence-transformers pandas pyarrow scipy scikit-learn onnxruntime vaderSentiment openpyxl requests
# vLLM 0.11.0 needs transformers 4.x; newer sentence-transformers would pull in 5.x
"$E/bin/pip" install -q "transformers==4.57.1" "sentence-transformers<5.2"

# Our GPU 0 is broken: hide it from every Python process in this env. Remove if your GPUs are all fine.
cat > "$E/lib/python3.12/site-packages/sitecustomize.py" <<'PY'
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
_v = [d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "1,2,3").split(",")]
os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(d for d in _v if d != "0")
PY

"$E/bin/python" -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__, 'gpus', torch.cuda.device_count())"
"$E/bin/hf" download Qwen/Qwen3-8B --quiet
"$E/bin/hf" download Aureliolo/game-review-reader-small --quiet
