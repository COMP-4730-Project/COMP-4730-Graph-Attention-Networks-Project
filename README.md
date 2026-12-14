# GAT Re-implementation, Tuning and Attention Analysis (COMP-4730, Fall 2026)

Project 5: re-implement and tune Graph Attention Networks (GAT), compare with GCN, and analyse attention entropy.
Authors: Aakanksha Mandal (setup, data, training loop, GCN/GAT, reproduction, tuning, report part 1) and Hoang Khanh Linh Nguyen (extra datasets, attention extraction, entropy analysis, GATv2/Const-GAT, comparisons, report part 2).

## Install
```bash
conda env create -f environment.yml && conda activate gat-project     # or: pip install -r requirements.txt
python -m pytest -q                                                    # tests: 64 passed, 10 skipped (network/GPU) offline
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

## Adding a model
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

See [README_EXTENSION.md](README_EXTENSION.md) for the full
eight-dataset comparison, entropy analysis, regularisation,
recovery and consolidation.

The original PPI benchmark is reported in Section 5 of the report.
Additional GATv2 and Const-GAT experiments using the default PPI
GAT architecture are available in `ppi_default_results/`.
Both models were evaluated over three seeds without additional tuning.

`run_all.sh` covers the original benchmark, not the extensions.
Run original benchmark reproduction in a separate checkout or back
up existing results first, since the runner writes to `results/`,
`configs/` and report files.

## PPI data (manual setup)
PyG normally downloads PPI from `data.dgl.ai`. If that host is unreachable, place the 12 raw files
(`train_graph.json`, `train_feats.npy`, `train_labels.npy`, `train_graph_id.npy`, and the same four for `valid` and `test`)
in `data/PPI/raw/`. PyG's `PPI` class then processes them without downloading:
```bash
mkdir -p data/PPI && unzip PPI_Dataset.zip -d data/PPI      # must create data/PPI/raw/train_graph.json
python -m src.train --dataset ppi --model gcn --seeds 0 --no-log --override max_epochs=2
```
Loaded statistics: 56,944 nodes, 50 features, 121 labels, 20/2/2 train/val/test graphs. A GPU is recommended for GAT on PPI (about 8 minutes per run on a Colab T4; it can run out of GPU memory if another process is using the GPU).

## Results summary (default configurations, test accuracy %; PPI micro-F1)
| Dataset | GCN | GAT | GAT in paper |
|---|---|---|---|
| Cora | 82.3 ± 0.8 | 83.0 ± 0.9 | 83.0 |
| Citeseer | 71.9 ± 0.5 | 72.0 ± 0.8 | 72.5 |
| Pubmed | 79.6 ± 0.2 | 78.1 ± 0.7 | 79.0 |
| PPI (3 seeds) | 0.507 ± 0.014 | 0.987 ± 0.001 | 0.973 |

Tuned results (validation-based random search, 20 configurations x 3 seeds) are in `results/main_results.csv`. PPI was not tuned in the original benchmark.
