"""Build reproduction and main-results tables (CSV + LaTeX) from results/results.csv."""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.utils import ROOT, get_default_config, config_id

DATASETS = ["cora", "citeseer", "pubmed", "ppi"]
# Paper values: accuracy (%) for Cora/Citeseer/Pubmed (GCN, GAT); micro-F1 for PPI GAT.
PAPER = {"cora": {"gcn": 81.5, "gat": 83.0}, "citeseer": {"gcn": 70.3, "gat": 72.5},
         "pubmed": {"gcn": 79.0, "gat": 79.0}, "ppi": {"gat": 0.973}}


def load_results(path):
    df = pd.read_csv(path)
    return df.drop_duplicates(["dataset", "model", "seed", "config_id"], keep="last")


def default_id(dataset, model):
    return config_id(dataset, model, get_default_config(dataset, model))


def tuned_id(dataset, model, configs_dir):
    p = Path(configs_dir) / f"best_{dataset}_{model}.json"
    return json.load(open(p))["config_id"] if p.exists() else None


def summarize(df, dataset, model, cid):
    """Return (mean, std, n) of test metric (accuracy in %, PPI as F1 in [0,1])."""
    if cid is None:
        return None
    s = df[(df.dataset == dataset) & (df.model == model) & (df.config_id == cid)]
    if s.empty:
        return None
    v = s.test_metric * (1 if dataset == "ppi" else 100)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v)


def _fmt(r, dataset):
    if r is None:
        return "n/a"
    d = 3 if dataset == "ppi" else 1
    return f"{r[0]:.{d}f} ± {r[1]:.{d}f}"


def build_tables(results_dir, configs_dir, out_dir=None):
    results_dir, out_dir = Path(results_dir), Path(out_dir or results_dir)
    df = load_results(results_dir / "results.csv")
    repro, main = [], []
    for ds in DATASETS:
        for m in ("gcn", "gat"):
            if ds == "ppi" and m == "gcn" and PAPER[ds].get(m) is None:
                pass
            d = summarize(df, ds, m, default_id(ds, m))
            t = summarize(df, ds, m, tuned_id(ds, m, configs_dir))
            paper = PAPER[ds].get(m)
            repro.append(dict(dataset=ds, model=m, paper=paper if paper is not None else "-",
                              ours=_fmt(d, ds), n_seeds=d[2] if d else 0,
                              diff=(round(d[0] - paper, 2) if d and paper is not None else "-")))
            main.append(dict(dataset=ds, model=m, default=_fmt(d, ds), tuned=_fmt(t, ds),
                             gain=(round(t[0] - d[0], 2) if d and t else "-")))
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("reproduction", repro), ("main_results", main)):
        t = pd.DataFrame(rows)
        t.to_csv(out_dir / f"{name}.csv", index=False, lineterminator="\n")
        with open(out_dir / f"{name}.tex", "w") as f:
            f.write(t.to_latex(index=False, escape=False).replace("±", "$\\pm$"))
    return repro, main


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default=str(ROOT / "results"))
    p.add_argument("--configs-dir", default=str(ROOT / "configs"))
    p.add_argument("--out-dir", default=None)
    a = p.parse_args(argv)
    r, m = build_tables(a.results_dir, a.configs_dir, a.out_dir)
    print(pd.DataFrame(r).to_string(index=False))
    print(pd.DataFrame(m).to_string(index=False))


if __name__ == "__main__":
    main()
