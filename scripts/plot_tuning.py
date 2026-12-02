"""Sensitivity figure: validation accuracy vs. heads and dropout from tuning CSVs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.utils import ROOT


def plot(results_dir, out):
    files = sorted(Path(results_dir).glob("tuning_*_gat.csv"))
    if not files:
        print("no tuning files found")
        return False
    fig, axes = plt.subplots(len(files), 2, figsize=(7, 2.6 * len(files)), squeeze=False)
    for i, f in enumerate(files):
        df = pd.read_csv(f)
        name = f.stem.replace("tuning_", "").replace("_gat", "")
        for j, col in enumerate(["heads", "dropout"]):
            ax = axes[i][j]
            vals = sorted(df[col].unique())
            ax.boxplot([df[df[col] == v].val_metric for v in vals])
            ax.set_xticklabels([str(v) for v in vals])
            ax.set_xlabel(col)
            ax.set_ylabel("val. accuracy")
            ax.set_title(f"{name}: {col}", fontsize=9)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    return True


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default=str(ROOT / "results"))
    p.add_argument("--out", default=str(ROOT / "report" / "figures" / "sensitivity.pdf"))
    a = p.parse_args(argv)
    plot(a.results_dir, a.out)


if __name__ == "__main__":
    main()
