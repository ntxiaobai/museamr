#!/usr/bin/env bash
set -euo pipefail

PYTHONPATH=src python scripts/train.py --config configs/museamr.yaml --fold 0 --device cpu --fast-dev-run
