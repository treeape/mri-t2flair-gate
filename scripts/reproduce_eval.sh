#!/bin/sh
# Reproduce P3 validation or evaluate the staged P4 test set under g3-freeze.
set -eu
python_bin=${PYTHON_BIN:-python}
config=configs/eval_frozen.yaml
case "${1:-}" in
    --test)
        shift
        exec "$python_bin" -m src.eval.p4_eval --config "$config" "$@"
        ;;
    --test-seg)
        shift
        exec "$python_bin" -m src.eval.validation_seg --cohort test --config "$config" \
            --methods Real C S_w1 S_w3 S_w0.3 G-b G-mc G-dis G-rand Global DNI "$@"
        ;;
    --test-masks)
        shift
        exec "$python_bin" -m src.infer.p4_seg_masks "$@" --config "$config"
        ;;
    --test-summary)
        shift
        exec "$python_bin" -m src.eval.p4_stats --config "$config" "$@"
        ;;
    --test-figures)
        shift
        exec "$python_bin" -m src.eval.p4_figures --config "$config" "$@"
        ;;
esac
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    printf '%s\n' 'Usage: scripts/reproduce_eval.sh <verified-prediction-directory> [results-directory]' >&2
    exit 2
fi
delivery=$1
out=${2:-results/val/b_eval}
workers=${EVAL_WORKERS:-1}
threads=${SEG_THREADS:-6}
mkdir -p "$out"
"$python_bin" -m src.eval.prepare_validation
"$python_bin" -m src.eval.validation --delivery "$delivery" --out "$out" --workers "$workers"
"$python_bin" -m src.eval.validation_metrics --delivery "$delivery" --config "$config" --out "$out" --workers "$workers"

dni_run=$("$python_bin" -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1],encoding="utf-8"))["fusion"]["DNI"].get("run_id",""))' "$config")
set -- Real C S_w1 S_w3 S_w0.3 G-b G-mc G-dis G-rand Global
if [ -n "$dni_run" ]; then
    set -- "$@" DNI
fi
"$python_bin" -m src.eval.validation_seg --delivery "$delivery" --config "$config" --out "$out/segmentation.csv" \
    --threads "$threads" --methods "$@" --resume
