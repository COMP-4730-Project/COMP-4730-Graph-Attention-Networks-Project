"""Dataset statistics table (ours vs. paper Table 1)."""
import argparse

import pandas as pd

from src.data import PAPER_STATS, dataset_statistics, get_dataset
from src.utils import ROOT


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(ROOT / "data"))
    p.add_argument("--out", default=str(ROOT / "results" / "dataset_stats.csv"))
    p.add_argument("--skip-ppi", action="store_true")
    a = p.parse_args(argv)
    rows = []
    for name in ["cora", "citeseer", "pubmed"] + ([] if a.skip_ppi else ["ppi"]):
        s = dataset_statistics(get_dataset(name, a.root))
        s["paper_edges"] = PAPER_STATS[name]["edges"]
        rows.append(s)
    df = pd.DataFrame(rows)
    from pathlib import Path
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False, lineterminator="\n")
    df.rename(columns=lambda c: c.replace("_", " ")).to_latex(a.out.replace(".csv", ".tex"), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
