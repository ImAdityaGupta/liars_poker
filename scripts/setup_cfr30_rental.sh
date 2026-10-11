#!/usr/bin/env bash
set -euo pipefail

repo=/root/liars_poker
mkdir -p "$repo"
if [[ ! -x "$repo/.venv/bin/python" ]]; then
    uv venv "$repo/.venv"
fi
uv pip install --python "$repo/.venv/bin/python" torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$repo/.venv/bin/python" numpy scipy pandas matplotlib
"$repo/.venv/bin/python" -c 'import numpy, torch; print(torch.__version__, torch.cuda.is_available()); assert torch.cuda.is_available()'
