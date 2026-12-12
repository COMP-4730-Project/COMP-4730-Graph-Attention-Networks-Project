# GAT Re-implementation, Tuning and Attention Analysis (COMP-4730, Fall 2026)

Project 5: re-implement and tune Graph Attention Networks (GAT), compare with GCN, and analyse attention entropy.
Authors: Aakanksha Mandal (setup, data, training loop, GCN/GAT, reproduction, tuning, report part 1) and Hoang Khanh Linh Nguyen (extra datasets, attention extraction, entropy analysis, GATv2/Const-GAT, comparisons, report part 2).

## Install
```bash
conda env create -f environment.yml && conda activate gat-project     # or: pip install -r requirements.txt
python -m pytest -q                                                    # tests; some require cached datasets
bash scripts/smoke_test.sh                                             # ~1 min, downloads Cora
```

## Run
| Task | Command |
|---|---|
| One model, several seeds | `python -m src.train --dataset cora --model gat --seeds 0-9` |
| Override hyper-parameters | `python -m src.train --dataset cora --model gat --seeds 0 --override lr=0.01 dropout=0.5` |
| Dataset statistics | `python -m scripts.dataset_stats` |
| Tuning (20 configs x 3 seeds, then 10 final seeds) | `python -m src.tune --dataset cora --model gat` |
| Tables / report numbers / figure | `python -m scripts.make_tables`, `python -m scripts.make_report_numbers`, `python -m scripts.plot_tuning` |
| Original benchmark only | `SKIP_PPI=1 bash run_all.sh` (or `SKIP_PPI=1 bash run_all.sh --quick`) |

Use `run(cfg)` from Python: `from src.train import run; run(dict(dataset="cora", model="gat", seed=0))`.

## Results format
All runs append to `results/results.csv` with columns
`dataset, model, seed, config_id, val_metric, test_metric, best_epoch, train_time_s, params`.
`config_id` is a hash of the dataset, model and hyper-parameters (not the seed). Tables keep the last row for each (dataset, model, seed, config_id).
Metric: accuracy for Cora/Citeseer/Pubmed, micro-F1 for PPI.

## Protocol
* Paper configurations in `configs/default_configs.json` (GAT paper, Sec. 3.3 / 3.4); early stopping with patience 100 as in the paper.
* Tuning: random search over `configs/search_space.json` (fixed sampling seed), selection on **validation** only. The whole GAT family (gat, gatv2, constgat, gat_entropy) uses the same space, budget and defaults.
* Best configurations are saved to `configs/best_<dataset>_<model>.json`.
* Notes: PyG stores each undirected edge twice, so edge counts differ slightly from the paper's Table 1. PPI GAT uses linear skip connections on all three layers.

## Adding a model (for Linh)
Put it in `src/models_extra.py` and register it with `@register_model("name")`. Its forward must be
`forward(x, edge_index, return_attention=False) -> (logits, [(edge_index, alpha), ...])`. Then
`python -m src.train --dataset cora --model name --seeds 0-9` works unchanged.

## Layout
`src/` code, `scripts/` tables and plots, `tests/` pytest, `configs/` settings, `report/` LaTeX, `docs/pr/` PR texts, `results/` CSVs.

## Troubleshooting
* `ModuleNotFoundError: src` – run commands from the repository root.
* Download fails – retry, or copy the `data/` folder from a machine that has it.
* Slow on CPU – use `colab_run.ipynb` (GPU) for tuning and PPI.


## Extension experiments
See [README_EXTENSION.md](README_EXTENSION.md) for the full eight-dataset comparison, entropy analysis, regularisation, recovery and consolidation. `run_all.sh` covers the original benchmark, not the extensions; the original PPI reproduction was not completed. The converted PPI experiment is exploratory and reported separately. Run original benchmark reproduction in a separate checkout or back up existing results first, since the runner writes to `results/`, `configs/` and report files.
