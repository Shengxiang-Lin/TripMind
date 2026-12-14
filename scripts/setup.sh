#!/usr/bin/env bash
# Run in a Python 3.11 environment. Retain existing project virtualenvs.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
variant="${TRIPMIND_TORCH_VARIANT:-cu128}"
case "$variant" in
    cu128|cpu) ;;
    *) echo "TRIPMIND_TORCH_VARIANT must be cu128 or cpu" >&2; exit 2 ;;
esac
if [[ ! -x .venv/bin/python ]]; then
    python -m venv .venv
fi
if ! .venv/bin/python -c "import torch; assert torch.__version__ == '2.9.1+$variant'" >/dev/null 2>&1; then
    .venv/bin/python -m pip install "torch==2.9.1+$variant" "torchvision==0.24.1+$variant" "torchaudio==2.9.1+$variant" --index-url "https://download.pytorch.org/whl/$variant"
fi
.venv/bin/python -m pip install -r requirements.txt
if [[ "$variant" == "cpu" ]]; then
    .venv/bin/python -c "import torch; assert torch.ones(2).sum().item() == 2; print('CPU runtime ready:', torch.__version__)"
else
    CUDA_VISIBLE_DEVICES="${TRIPMIND_GPU_INDEX:-0}" .venv/bin/python - <<'PY'
import torch
assert torch.cuda.is_available(), 'CUDA is unavailable'
assert torch.ones(2, device='cuda').sum().item() == 2
print('CUDA runtime ready:', torch.__version__, torch.version.cuda)
PY
fi
