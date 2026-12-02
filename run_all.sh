#!/usr/bin/env bash
# Reproduce everything for Aakanksha's half of the project.
#   ./run_all.sh            full run (hours on CPU; use a GPU / Colab for PPI + tuning)
#   ./run_all.sh --quick    ~10 min sanity run, writes to results_quick/ and configs_quick/
# Env: PYTHON=python  SKIP_PPI=1 (skip PPI)
set -e
PY=${PYTHON:-python}
cd "$(dirname "$0")"
if [ "$1" = "--quick" ]; then
  RES=results_quick; CFG=configs_quick; SEEDS=0,1; PPI_SEEDS=0; TUNE="--quick"; PPI_OVR="--override max_epochs=2"
else
  RES=results; CFG=configs; SEEDS=0-9; PPI_SEEDS=0-4; TUNE=""; PPI_OVR=""
fi
mkdir -p $RES $CFG report/figures
echo "== 1/5 tests";            $PY -m pytest -q
echo "== 2/5 dataset stats";    $PY -m scripts.dataset_stats --out $RES/dataset_stats.csv ${SKIP_PPI:+--skip-ppi}
echo "== 3/5 reproduction runs (default paper configs)"
for ds in cora citeseer pubmed; do
  for m in gcn gat; do $PY -m src.train --dataset $ds --model $m --seeds $SEEDS --results-path $RES/results.csv; done
done
if [ -z "$SKIP_PPI" ]; then
  $PY -m src.train --dataset ppi --model gat --seeds $PPI_SEEDS --results-path $RES/results.csv $PPI_OVR
  $PY -m src.train --dataset ppi --model gcn --seeds ${PPI_SEEDS%%-*}$([ "$PPI_SEEDS" = "0-4" ] && echo "-2") --results-path $RES/results.csv $PPI_OVR
fi
echo "== 4/5 tuning"
for ds in cora citeseer pubmed; do
  for m in gcn gat; do $PY -m src.tune --dataset $ds --model $m $TUNE --results-dir $RES --configs-dir $CFG; done
done
echo "== 5/5 tables, numbers, figures"
$PY -m scripts.make_tables --results-dir $RES --configs-dir $CFG
$PY -m scripts.make_report_numbers --results-dir $RES --configs-dir $CFG --out $RES/numbers.tex
$PY -m scripts.plot_tuning --results-dir $RES --out $RES/sensitivity.pdf
if [ "$1" != "--quick" ]; then
  cp $RES/numbers.tex report/numbers.tex
  cp $RES/dataset_stats.tex report/dataset_stats_table.tex
  cp $RES/sensitivity.pdf report/figures/sensitivity.pdf
  echo "Copied numbers.tex, dataset_stats_table.tex and sensitivity.pdf into report/"
fi
echo "DONE. Outputs in $RES/"
