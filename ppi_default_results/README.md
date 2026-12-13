# PPI default architecture comparison

Three seeds (0–2) per variant, no tuning. Default PPI GAT architecture: three layers, four hidden heads of 256 units, six output heads, skip connections. Same PPI files as the original benchmark, per teammate confirmation. Historical tuned results remain in `extension_results/ppi/`.

| Model | Mean test micro-F1 | Sample SD | Seeds |
|---|---:|---:|---|
| GATv2 | 0.9884 | 0.0010 | 0–2 |
| Const-GAT | 0.9758 | 0.0018 | 0–2 |
