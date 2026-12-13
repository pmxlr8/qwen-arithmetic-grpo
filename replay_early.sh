#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p replay/early
python src/predict.py --prompt working --adapter early/adapter --data data/validation.csv --out replay/early/validation.csv
python src/predict.py --prompt working --adapter early/adapter --data data/test.csv --out replay/early/submission.csv
cmp early/submission.csv replay/early/submission.csv
echo "Early submission matches byte for byte."
