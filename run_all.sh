#!/usr/bin/env bash
# Reproduce every number, table and figure of the paper.
set -euo pipefail
cd "$(dirname "$0")"

python src/download_data.py --out data/911.csv
python src/prepare.py --raw data/911.csv --out data/processed/incidents.csv --summary results/data_summary.json
python src/experiments.py --incidents data/processed/incidents.csv --stage all
python src/tables.py
python src/figures.py --incidents data/processed/incidents.csv
