#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test -f data/train.csv && test -f data/validation.csv || exit 1
mkdir -p train_output
python src/sft.py --prompt working --reserve --seed 71 --rank 8 --alpha 16 --targets q_proj,v_proj,o_proj --working flipunits --product_weight 3 --lr 1e-4 --epochs 2 --bs 16 --micro 4 --out train_output/warm_flipunits
python src/grpo.py --prompt working --reserve --seed 71 --rank 8 --alpha 16 --targets q_proj,v_proj,o_proj --init_adapter train_output/warm_flipunits/adapter --require_update --product_weight 9 --steps 100 --G 8 --bs 16 --ga 1 --lr 1.2e-5 --temperature 1.25 --scheduler cosine --eval_every 20 --out train_output/product_flipunits
echo "Re-trained adapter in train_output/product_flipunits/best_adapter"
python src/predict.py --prompt working --adapter train_output/product_flipunits/best_adapter --data data/validation.csv --out train_output/validation_flipunits.csv
python src/predict.py --prompt working --adapter train_output/product_flipunits/best_adapter --data data/train.csv --out train_output/train_flipunits.csv
python src/score_reserve.py train_output/train_flipunits.csv
