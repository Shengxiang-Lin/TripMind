#!/usr/bin/env bash
# Run after `conda activate tripmind`; keep the conda environment intact.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ ! -x .venv/bin/python ]]; then
    python -m venv --system-site-packages .venv
fi
if ! .venv/bin/python -c 'import torch; assert torch.__version__ == "2.9.1+cu128"' >/dev/null 2>&1; then
    .venv/bin/python -m pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
fi
.venv/bin/python -m pip install -r requirements.txt
CUDA_VISIBLE_DEVICES="${TRIPMIND_GPU_INDEX:-1}" .venv/bin/python - <<'PY'
import torch
assert torch.cuda.is_available(), 'CUDA is unavailable'
assert torch.ones(2,device='cuda').sum().item() == 2
print('Runtime ready:', torch.__version__, torch.version.cuda)
PY
