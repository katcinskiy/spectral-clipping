#!/bin/bash
# Memory table: every GPT-2 size with norm and spectral clipping on one GPU.
# Each run is a separate process, so peak statistics never leak between runs.
#
# Environment variables (all optional):
#   OUT_DIR  where logs and results.txt go (default: ./memory_results)
#   MODELS   space-separated subset of: gpt2 gpt2-medium gpt2-large gpt2-xl
#   MODES    space-separated subset of: norm spectral
#   RANK     truncated-SVD rank for spectral clipping (default: 64)
#   PYTHON   python interpreter (default: python3)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-memory_results}"
MODELS="${MODELS:-gpt2 gpt2-medium gpt2-large gpt2-xl}"
MODES="${MODES:-norm spectral}"
RANK="${RANK:-64}"
PYTHON="${PYTHON:-python3}"

mkdir -p "$OUT_DIR"
nvidia-smi > "$OUT_DIR/nvidia-smi.txt" 2>&1 || true
: > "$OUT_DIR/results.txt"

for model in $MODELS; do
    for mode in $MODES; do
        log="$OUT_DIR/${model}_${mode}.log"
        "$PYTHON" "$HERE/measure_training_memory.py" \
            --model "$model" --mode "$mode" --rank "$RANK" 2>&1 | tee "$log"
        grep '^RESULT' "$log" >> "$OUT_DIR/results.txt"
    done
done

echo "Results written to $OUT_DIR/results.txt"
