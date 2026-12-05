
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
    """Calculate Spearman correlation when defined."""

    if len(x) < 2:
        return np.nan

    if x.nunique() < 2 or y.nunique() < 2:
        return np.nan

    return spearmanr(x, y).statistic


def entropy_correlations(df, output_dir):
    """Study the relationship between entropy,
    node degree and prediction correctness."""

    rows = []

    keys = [
        "dataset",
        "model",
        "layer",
        "seed"
    ]

    # Only use test nodes for prediction analysis
    test_nodes = df[df["test"]]

    for key, group in test_nodes.groupby(keys):

        # Average attention entropy across heads
        nodes = group.groupby("node").agg(
            entropy=("entropy", "mean"),
            degree=("degree", "first"),
            correct=("correct", "first")
        )

        degree_rho = safe_correlation(
            nodes["entropy"],
            nodes["degree"]
        )

        correctness_rho = safe_correlation(
            nodes["entropy"],
            nodes["correct"]
        )

        rows.append({
            **dict(zip(keys, key)),
            "n_nodes": len(nodes),
            "degree_rho": degree_rho,
            "correctness_rho": correctness_rho
        })

    results = pd.DataFrame(rows)

    results.to_csv(
        output_dir / "entropy_correlations.csv",
        index=False
    )

    return results
