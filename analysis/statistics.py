
import numpy as np
import pandas as pd

from scipy.stats import ttest_rel, spearmanr


def summarize_results(df, output_dir):
    """Calculate mean performance and standard deviation."""

    summary = df.groupby(
        ["dataset", "model"]
    ).agg(
        mean=("test_metric", "mean"),
        std=("test_metric", "std"),
        n=("seed", "count"),
        time_mean=("train_time_s", "mean"),
        params=("params", "first")
    ).reset_index()

    summary.to_csv(
        output_dir / "variants_summary.csv",
        index=False
    )

    return summary


def paired_tests(df, output_dir):
    """Compare GAT against the other models."""

    rows = []

    for dataset, group in df.groupby("dataset"):

        wide = group.pivot(
            index="seed",
            columns="model",
            values="test_metric"
        )

        for other in ["gcn", "gatv2", "constgat"]:

            if "gat" not in wide or other not in wide:
                continue

            pair = wide[["gat", other]].dropna()

            if len(pair) < 2:
                continue

            difference = pair["gat"] - pair[other]

            if np.allclose(difference, 0):
                statistic = 0.0
                p_value = 1.0

            else:
                result = ttest_rel(
                    pair["gat"],
                    pair[other]
                )

                statistic = result.statistic
                p_value = result.pvalue

            rows.append({
                "dataset": dataset,
                "comparison": f"gat vs {other}",
                "n": len(pair),
                "mean_difference": difference.mean(),
                "t_statistic": statistic,
                "p_value": p_value
            })

    columns = [
        "dataset",
        "comparison",
        "n",
        "mean_difference",
        "t_statistic",
        "p_value"
    ]

    results = pd.DataFrame(rows, columns=columns)

    # Bonferroni correction within each dataset
    if not results.empty:

        counts = results.groupby(
            "dataset"
        )["p_value"].transform("count")

        results["adjusted_p"] = (
            results["p_value"] * counts
        ).clip(upper=1.0)

        results["significant"] = (
            results["adjusted_p"] < 0.05
        )

    results.to_csv(
        output_dir / "variants_tests.csv",
        index=False
    )

    return results


def summarize_entropy(df, output_dir):
    """Summarize attention entropy across experimental seeds."""

    keys = [
        "dataset",
        "model",
        "layer"
    ]

    seed_means = df.groupby(
        keys + ["seed"]
    )["entropy"].mean()

    summary = seed_means.groupby(
        keys
    ).agg(
        ["mean", "std", "count"]
    ).reset_index()

    summary.to_csv(
        output_dir / "entropy_summary.csv",
        index=False
    )

    # Entropy for individual attention heads
    head_summary = df.groupby(
        keys + ["head", "seed"]
    )["entropy"].mean()

    head_summary = head_summary.groupby(
        keys + ["head"]
    ).agg(
        ["mean", "std", "count"]
    ).reset_index()

    head_summary.to_csv(
        output_dir / "entropy_heads.csv",
        index=False
    )

    return summary


def safe_correlation(x, y):
    """Calculate Spearman correlation for nonconstant variables."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        return np.nan
    if np.allclose(x, x[0], rtol=0, atol=1e-10):
        return np.nan
    if np.allclose(y, y[0], rtol=0, atol=1e-10):
        return np.nan
    return spearmanr(x, y).statistic


def entropy_correlations(df, output_dir):
    """Study entropy, degree and correctness on test nodes."""
    rows = []
    keys = ["dataset", "model", "layer", "seed"]
    test_nodes = df[df["test"]]

    for key, group in test_nodes.groupby(keys):
        nodes = group.groupby("node").agg(
            entropy=("entropy", "mean"),
            degree=("degree", "first"),
            correct=("correct", "first")
        )

        if key[1] == "constgat":
            if not np.allclose(nodes["entropy"], 1.0,
                               rtol=0, atol=1e-5):
                raise ValueError(f"Unexpected Const-GAT entropy: {key}")
            degree_rho = np.nan
            correctness_rho = np.nan
        else:
            degree_rho = safe_correlation(nodes["entropy"], nodes["degree"])
            correctness_rho = safe_correlation(nodes["entropy"], nodes["correct"])

        rows.append({
            **dict(zip(keys, key)),
            "n_nodes": len(nodes),
            "degree_rho": degree_rho,
            "correctness_rho": correctness_rho
        })

    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "entropy_correlations.csv", index=False)
    return results
