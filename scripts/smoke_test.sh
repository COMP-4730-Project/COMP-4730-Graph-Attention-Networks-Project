#!/usr/bin/env bash
# ~1 minute check that everything works (downloads Cora on first run).
set -e
PY=${PYTHON:-python}
cd "$(dirname "$0")/.."
$PY -m src.train --dataset cora --model gat --seeds 0 --no-log --override max_epochs=20
$PY -m src.train --dataset cora --model gcn --seeds 0 --no-log --override max_epochs=20
echo "SMOKE TEST OK"
