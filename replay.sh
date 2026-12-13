#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p replay
python src/predict.py --prompt working --adapter adapter --data data/validation.csv --out replay/validation.csv
python src/predict.py --prompt working --adapter adapter --data data/test.csv --out replay/submission.csv
cmp submission.csv replay/submission.csv
echo "Submission matches byte for byte."
