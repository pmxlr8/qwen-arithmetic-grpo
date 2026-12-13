#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p comparison_output
python src/baseline.py predict --data data/validation.csv --output comparison_output/frozen.csv
python src/baseline.py train --data data/train.csv --steps 150 --seed 42 --output comparison_output/starter
python src/baseline.py predict --adapter comparison_output/starter/adapter --data data/validation.csv --output comparison_output/starter.csv
