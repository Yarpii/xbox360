#!/usr/bin/env bash

SCRIPT_SOURCE="${BASH_SOURCE[0]:-$0}"
ROOT_DIR="$(cd "$(dirname "$SCRIPT_SOURCE")/.." && pwd)"
VENV_DIR="$ROOT_DIR/.venv-tf"

if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
    echo "TensorFlow environment not found at $VENV_DIR" >&2
    echo "Create it with: python3 -m venv .venv-tf" >&2
    return 1 2>/dev/null || exit 1
fi

source "$VENV_DIR/bin/activate"

SITE_PACKAGES="$(python -c 'import site; print(site.getsitepackages()[0])')"
CUDA_LIBRARY_DIRS=(
    "$SITE_PACKAGES/nvidia/cudnn/lib"
    "$SITE_PACKAGES/nvidia/cublas/lib"
    "$SITE_PACKAGES/nvidia/cuda_nvrtc/lib"
)

for library_dir in "${CUDA_LIBRARY_DIRS[@]}"; do
    if [[ -d "$library_dir" ]]; then
        LD_LIBRARY_PATH="$library_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
done
export LD_LIBRARY_PATH

echo "TensorFlow environment active."
echo "LD_LIBRARY_PATH configured for TensorFlow GPU runtime."
