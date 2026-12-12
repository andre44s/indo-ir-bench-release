#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
ENV="${ENV:-$ROOT/env}"

if command -v mamba &>/dev/null; then
    CONDA=mamba
elif command -v conda &>/dev/null; then
    CONDA=conda
else
    echo "error: conda or mamba not found"
    exit 1
fi

if [ ! -d "$ENV" ]; then
    $CONDA create --prefix "$ENV" python=3.11 -y
fi

$CONDA install --prefix "$ENV" -c conda-forge openjdk=21 -y

$CONDA run --prefix "$ENV" pip install -r "$SCRIPT_DIR/requirements.txt"

echo ""
echo "done"
