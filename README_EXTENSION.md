
# GAT Extensions and Attention Analysis (COMP-4730, Fall 2026)

Project 5: extend the GAT benchmark with additional datasets, GATv2,
Const-GAT, attention entropy analysis and entropy regularisation.

Author: Hoang Khanh Linh Nguyen (additional datasets, model variants,
attention extraction, entropy analysis, statistical comparisons,
entropy regularisation, visualisation and report part 2).

## Install
```bash
python -m pip install -r requirements.txt
python -m pip install networkx
python -m pytest -q
```

The extension uses the existing project environment and training
framework. See `README.md` for the original installation instructions.
`requirements_extension.txt` is a historical local CPU package snapshot, not a portable CUDA installation specification. See `environment_extension.txt` for hardware and environment details.

## Additional datasets

| Dataset | Nodes | Features | Classes |
|---|---:|---:|---:|
| Amazon Photo | 7650 | 745 | 8 |
| Amazon Computers | 13752 | 767 | 10 |
| Coauthor CS | 18333 | 6805 | 15 |
| Coauthor Physics | 34493 | 8415 | 5 |

The additional datasets use 20 training nodes per class,
500 validation nodes and 1000 test nodes. Splits are generated
using controlled random seeds.

## Model variants

| Model | Description |
|---|---|
| GCN | Original degree-based aggregation baseline |
| GAT | Original learned-attention model |
| GATv2 | Dynamic attention using PyG's GATv2Conv |
| Const-GAT | Uniform attention with trainable feature transformations |
| Entropy-GAT | GAT with an additional entropy regularisation term |

GATv2, Const-GAT and Entropy-GAT reuse the existing GAT
architecture and are registered in `src/models_extra.py`.

## Run

| Task | Command |
|---|---|
| Quick pipeline check | `python -m scripts.run_extension --dataset cora --quick --no-tune` |
| Quick tuning check | `python -m scripts.run_extension --dataset cora --quick` |
| Full model comparison | `python -m scripts.run_extension --dataset cora` |
| Reduced-budget comparison | `python -m scripts.run_extension --dataset cora --budget` |
| Selected models | `python -m scripts.run_extension --dataset cora --models gat gatv2` |
| Train GATv2 | `python -m src.train --dataset cora --model gatv2 --seeds 0-9` |
| Train Const-GAT | `python -m src.train --dataset cora --model constgat --seeds 0-9` |
| Quick entropy penalty | `python -m scripts.run_entropy_penalty --dataset cora --quick` |
| Full entropy penalty | `python -m scripts.run_entropy_penalty --dataset cora` |
| Improve penalty figures | `python -m scripts.plot_penalty_results` |
| Consolidate full results | `python -m scripts.consolidate_results` |

Supported comparison datasets: `cora`, `citeseer`, `pubmed`,
`ppi`, `amazon_photo`, `amazon_computers`, `coauthor_cs`
and `coauthor_physics`.

## Protocol

* Reuse the original training loop, model registry and tuning
  framework.
* Full comparison: 20 configurations x 3 tuning seeds,
  followed by evaluation seeds 0–9. Tuning uses seeds 0–2,
  which overlap with evaluation; evaluation is not fully independent
  of hyperparameter selection.
* Existing tuned GCN/GAT configurations are reused on citation
  datasets when available.
* Reduced-budget comparison: 5 configurations x 2 tuning seeds,
  followed by 5 evaluation seeds.
* Hyper-parameters are selected using validation performance only.
* All models use the same dataset split for a given seed.
* Accuracy is used for single-label classification and micro-F1
  for PPI.
* Quick experiments are used for implementation checks only.

## PPI default-architecture comparison

The usual PyG dataset download failed. We used the GraphSAGE-format
archive from https://github.com/JiaxuanYou/P-GNN/blob/master/data/ppi.zip.
Graph membership is reconstructed from contiguous node-ID blocks;
features, labels, edges and split flags are preserved. Both team members used the same PPI files (56,944 nodes, 50 features,
121 labels, 20/2/2 graphs). The final comparison uses micro-F1; no node
entropy is extracted.

From the repository root, for a new data directory:

```bash
python -m scripts.convert_ppi --archive ppi.zip --verify
```

Alternatively, install our already converted archive (do not overwrite
an existing different dataset):

```bash
python -m scripts.prepare_ppi --archive PPI_Dataset.zip --verify
```

The historical tuned PPI experiment can be resumed with:

```bash
python -m scripts.recover_ppi --dataset ppi
```

For the final comparison, use the default GAT architecture with no tuning.
Run these commands once in a CUDA-enabled environment with an empty output directory:

```bash
mkdir -p ppi_default_results
python -m src.train --dataset ppi --model gatv2 --seeds 0-2 --results-path ppi_default_results/gatv2.csv --override device=cuda
python -m src.train --dataset ppi --model constgat --seeds 0-2 --results-path ppi_default_results/constgat.csv --override device=cuda
```

The new means and sample standard deviations are 0.9884 +/- 0.0010
(GATv2) and 0.9758 +/- 0.0018 (Const-GAT). The original benchmark
reports GAT 0.987 and GCN 0.507. Do not mix the new CSVs with the
historical tuned PPI CSVs.

Preserve the original archive, conversion script, and results for
reproducibility. Keep CPU/GPU training-time comparisons separate.

## Attention entropy

Attention coefficients are extracted in evaluation mode with
dropout disabled. Incoming attention weights are verified to
sum to one for each node and head.

Shannon entropy is calculated for each node, layer and head:

    H = -sum(alpha * log2(alpha))

Normalised entropy:

    H_norm = H / log2(degree)

Degree includes the self-loop. Nodes with degree <= 1 are
excluded from the normalised entropy analysis.

The analysis includes:

* Entropy distributions by layer and dataset.
* Entropy across attention heads.
* Entropy versus node degree.
* Entropy versus prediction correctness.
* Comparison of GAT, GATv2 and Const-GAT.

Const-GAT provides a maximum-entropy reference
(H_norm = 1 for eligible nodes). Spearman correlations for constant entropy are undefined (NaN), not zero.

Entropy extraction is currently limited to single-label datasets.

## Entropy regularisation

The modified training objective is:

    loss = cross_entropy + lambda * mean_normalised_entropy

Positive lambda encourages concentrated attention, while
negative lambda encourages uniform attention.

Tested lambda values: -0.05, -0.01, 0, 0.01, 0.05.

The penalty experiments use five seeds per setting on Cora,
Citeseer, Pubmed and Amazon Photo (100 training runs).

An additional forward pass with dropout disabled is used
to calculate the entropy term while preserving gradients.

## Statistical analysis

* Mean and sample standard deviation across evaluation seeds.
* Paired t-tests comparing GAT with GCN, GATv2 and Const-GAT.
* Bonferroni correction within each dataset.
* Spearman correlation between entropy and node degree,
  and between entropy and prediction correctness.
* Significance threshold: 0.05.

Statistical tests are interpreted as exploratory comparisons
because repeated runs use the same underlying graphs.

## Results format

Full comparison results are stored separately from the original
benchmark in `extension_results/<dataset>/`.

| File | Description |
|---|---|
| `results.csv` | Individual training runs |
| `variants_summary.csv` | Mean performance, std, runtime and parameters |
| `variants_tests.csv` | Paired tests and adjusted p-values |
| `entropy_nodes.csv.gz` | Node-level entropy observations |
| `entropy_summary.csv` | Entropy by model and layer |
| `entropy_heads.csv` | Entropy by attention head |
| `entropy_correlations.csv` | Degree and correctness correlations |
| `tuning_*.csv` | Hyper-parameter search results, when tuning is performed |
| `configs/` | Configurations generated during tuning |
| `figures/` | Attention analysis figures |

Entropy-penalty results are stored in
`penalty_results/<dataset>/`.

| File | Description |
|---|---|
| `penalty_runs.csv` | Individual regularisation experiments |
| `penalty_summary.csv` | Accuracy and entropy across seeds |
| `lambda_accuracy.png` | Accuracy versus lambda |
| `lambda_entropy.png` | Entropy versus lambda |
| `entropy_accuracy.png` | Accuracy versus attention entropy |
| `improved_figures/` | Revised PNG and PDF figures |

Consolidated tables are generated in `extension_summary/` (13 CSVs).
The main accuracy table excludes PPI. The consolidated PPI micro-F1 table
contains historical tuned results only; the final comparison uses
`ppi_default_results/` and the Section 5 benchmark.

## Full workflow and recovery
Run the following from the repository root in a fresh checkout with the
required datasets/configurations. Do not rerun these training commands over
completed results. In PowerShell, for example:

```powershell
foreach ($d in @("cora","citeseer","pubmed","amazon_photo","amazon_computers","coauthor_cs","coauthor_physics")) {
    python -m scripts.run_extension --dataset $d
    if ($LASTEXITCODE -ne 0) { throw "Experiment failed: $d" }
}
```

Prepare PPI as described above; use the default-architecture commands for the final comparison. The recovery runner is for historical tuned experiments only.
Run the regularisation sweep on cora, citeseer, pubmed and amazon_photo
using `python -m scripts.run_entropy_penalty --dataset <dataset>`.
For an interrupted Amazon Computers experiment with all four tuned configs
saved, use `python -m scripts.recover_amazon_computers`. For Coauthor CS or
Physics, use `python -m scripts.recover_extension --dataset coauthor_cs`
(or `coauthor_physics`). These runners can replay missing observations;
retain original backups and do not run competing writers on the same folder.

For a fresh Colab runtime restore the project and dependencies, mount Drive,
and link the project's `extension_results` to the persistent Drive results
folder before launching a recovery runner. Check CUDA availability and the
resolved output directory. Keep the saved CSVs, configs and entropy caches.

After training, with all seven raw entropy archives available, run:

```bash
python -m scripts.regenerate_entropy_correlations
python -m scripts.consolidate_results
python -m pytest tests -v
```

The regeneration command backs up original correlation CSVs under
`analysis_backups/`; it does not retrain models. Consolidation reads the
corrected source CSVs and validates 320 historical evaluations, 1,560 new tuning trials
and 100 regularisation runs. Raw entropy archives and recovery caches can be
kept outside GitHub, but are required for regeneration or recovery; the
published summary CSVs suffice for consolidation. Preserve these raw
artifacts privately. The reported results use both CPU and GPU; runtime
comparisons across devices are not controlled benchmarks.

## Report build
From `report/`, run `latexmk -pdf main.tex` (requires Perl with MiKTeX),
or run `pdflatex main.tex`, `bibtex main`, and `pdflatex main.tex` twice.
Retain report figure assets and bibliography source. Do not regenerate
original benchmark report numbers over the final report without review.


Quick and reduced-budget results are stored separately and
are excluded from the full-results consolidation script.

## Layout

`src/data_extra.py` additional datasets,
`src/models_extra.py` model variants,
`analysis/` attention extraction, entropy, statistics and plots,
`scripts/` experiment runners and results consolidation,
`tests/` unit and integration tests,
`extension_results/` full comparison results,
`penalty_results/` entropy regularisation results.

Report contributions: Sections 6-8 (attention analysis,
discussion and conclusion), with additional reproduction
instructions in Section 9.

## Testing

```bash
python -m pytest tests/test_extension_data.py -v
python -m pytest tests/test_extension_attention.py -v
python -m pytest tests/test_entropy_extension.py -v
python -m pytest tests/test_attention_entropy_integration.py -v
python -m pytest tests/test_extension_models.py -v
python -m pytest tests/test_extension_training.py -v
python -m pytest tests/test_extension_plots.py -v
python -m pytest tests/test_entropy_penalty.py -v
```

Dataset and training integration tests may require downloads
when the datasets are not already cached.

## Troubleshooting

* `ModuleNotFoundError: src` - run commands from the repository root.
* Existing results error - rename or back up the previous
  experiment folder before rerunning.
* Interrupted PPI experiment - use `scripts.recover_ppi` as above.
* Interrupted Coauthor experiment - use `python -m scripts.recover_extension --dataset coauthor_cs`
  (or `coauthor_physics`) with the saved full results. Do not launch duplicate runs.
* Slow on CPU - use reduced-budget experiments or a GPU environment.
* High memory usage - run larger datasets individually.
* Parallel experiments - use different datasets and output
  directories to avoid file conflicts.
* Entropy close to one - use the entropy deficit figures
  to examine small deviations from uniform attention.

## References

* Velickovic et al. Graph Attention Networks. ICLR, 2018.
* Kipf and Welling. Semi-Supervised Classification with
  Graph Convolutional Networks. ICLR, 2017.
* Brody et al. How Attentive Are Graph Attention Networks?
  ICLR, 2022.
* Shchur et al. Pitfalls of Graph Neural Network Evaluation.
  2018.
* Shannon. A Mathematical Theory of Communication. 1948.
* Fey and Lenssen. Fast Graph Representation Learning with
  PyTorch Geometric. 2019.
