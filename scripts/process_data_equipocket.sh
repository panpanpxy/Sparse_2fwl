#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data/data}"
PYTHON="${PYTHON:-python3}"
MSMS_PATH="${MSMS_PATH:-}"

if [ -z "${N_JOBS:-}" ]; then
    if command -v nproc >/dev/null 2>&1; then
        N_JOBS="$(nproc)"
    elif command -v getconf >/dev/null 2>&1; then
        N_JOBS="$(getconf _NPROCESSORS_ONLN)"
    else
        N_JOBS=1
    fi
fi

if [ -z "$MSMS_PATH" ]; then
    if command -v msms >/dev/null 2>&1; then
        MSMS_PATH="$(dirname "$(command -v msms)")"
    else
        echo "MSMS was not found. Set MSMS_PATH to the directory containing the msms executable." >&2
        exit 1
    fi
fi

# Process all datasets in data/data/<dataset>/raw.
for dataset_dir in "$DATA_ROOT"/*; do
    raw_dir="$dataset_dir/raw"
    if [ -d "$raw_dir" ]; then
        echo "Processing EquiPocket features: $raw_dir"

        "$PYTHON" "$SCRIPT_DIR/protein_feature.py" \
            -i "$raw_dir" \
            -j "$N_JOBS" \
            -m "$MSMS_PATH"
        "$PYTHON" "$SCRIPT_DIR/extract_binding_atoms.py" \
            -p "$raw_dir" \
            -j "$N_JOBS" \
            -t 4.0 \
            -b processes
    fi
done

echo "All folders processed."
