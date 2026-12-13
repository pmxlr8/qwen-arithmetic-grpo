#!/usr/bin/env bash
# Matched secondary study. Run sequentially on one T4 or pass one format and one placement.
set -euo pipefail
cd "$(dirname "$0")"
test -f data/train.csv && test -f data/validation.csv || exit 1
out=train_output/placement
mkdir -p "$out"
run_configuration() {
    local format=$1 placement=$2 rank alpha targets
    case "$placement" in
        qv)  rank=12; alpha=24; targets=q_proj,v_proj ;;
        qvo) rank=8; alpha=16; targets=q_proj,v_proj,o_proj ;;
        *) echo 'Expected qv or qvo' >&2; return 2 ;;
    esac
    [[ $format == units || $format == flipunits ]] || return 2
    local key="${placement}_${format}"
    local shared=(--prompt working --reserve --seed 113 --rank "$rank" --alpha "$alpha" --targets "$targets")
    python src/sft.py "${shared[@]}" --working "$format" --product_weight 3 --lr 1e-4 --epochs 2 --bs 16 --micro 4 --out "$out/warm_$key"
    python src/grpo.py "${shared[@]}" --init_adapter "$out/warm_$key/adapter" --require_update --product_weight 9 --steps 80 --G 8 --bs 16 --ga 1 --lr 9e-6 --temperature 1.25 --scheduler cosine --eval_every 20 --out "$out/product_$key"
    for split in validation train; do
        python src/predict.py --prompt working --adapter "$out/product_$key/best_adapter" --data "data/$split.csv" --out "$out/${split}_$key.csv"
    done
    python src/score_reserve.py "$out/train_$key.csv"
}
if [[ $# == 0 ]]; then
    for format in units flipunits; do
        for placement in qv qvo; do run_configuration "$format" "$placement"; done
    done
elif [[ $# == 2 ]]; then
    run_configuration "$1" "$2"
else
    echo 'Usage: bash placement.sh [units|flipunits qv|qvo]' >&2
    exit 2
fi
