#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data/data}"
PYTHON="${PYTHON:-python3}"
ESM_DEVICE="${ESM_DEVICE:-auto}"
ESM_BATCH_SIZE="${ESM_BATCH_SIZE:-1}"

if [ -z "${N_JOBS:-}" ]; then
    if command -v nproc >/dev/null 2>&1; then
        N_JOBS="$(nproc)"
    elif command -v getconf >/dev/null 2>&1; then
        N_JOBS="$(getconf _NPROCESSORS_ONLN)"
    else
        N_JOBS=1
    fi
fi

# Process all datasets in data/data/<dataset>/raw.
for dataset_dir in "$DATA_ROOT"/*; do
    raw_dir="$dataset_dir/raw"
    if [ -d "$raw_dir" ]; then
        echo "Processing VN-EGNN features: $raw_dir"
        "$PYTHON" "$SCRIPT_DIR/generate_esm_embeddings.py" \
            -p "$raw_dir" \
            -j 1 \
            -b "$ESM_BATCH_SIZE" \
            -d "$ESM_DEVICE" \
            -o npz
        "$PYTHON" "$SCRIPT_DIR/extract_binding_info.py" \
            -p "$raw_dir" \
            -j "$N_JOBS" \
            -t 4.0 \
            -b processes
    fi
done

echo "All folders processed."
