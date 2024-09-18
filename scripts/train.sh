#!/usr/bin/env bash
set -euo pipefail

python scripts/make_sample_dataset.py
python -m src.train --config configs/default.yaml
python -m src.evaluate --checkpoint checkpoints/best.pt --output-dir results
