
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_distribution(df, path):
    """Plot the distribution of normalized entropy."""

    fig, ax = plt.subplots(figsize=(7, 4))

    for layer, group in df.groupby("layer"):

        ax.hist(
            group["entropy"].clip(0, 1),
            bins=25,
            range=(0, 1),
            density=True,
            alpha=0.5,
            label=f"Layer {layer}"
        )

    ax.set_xlabel("Normalized entropy")
    ax.set_ylabel("Density")
    ax.set_title("Attention Entropy Distribution")
    ax.set_xlim(0, 1)
    ax.legend()

    save_figure(fig, path)


def plot_degree(df, path):
    """Compare attention entropy across node degrees."""

    df = df.copy()

    df["degree_group"] = pd.cut(
        df["degree"],
        bins=[1, 3, 7, 15, float("inf")],
        labels=["2-3", "4-7", "8-15", "16+"]
    )

    fig, ax = plt.subplots(figsize=(7, 4))

    for layer, group in df.groupby("layer"):

        means = group.groupby(
            "degree_group",
            observed=True
        )["entropy"].mean()

        ax.plot(
            means.index.astype(str),
            means.values,
            marker="o",
            label=f"Layer {layer}"
        )

    ax.set_xlabel("Node degree (including self-loop)")
    ax.set_ylabel("Mean normalized entropy")
    ax.set_title("Attention Entropy vs. Node Degree")
    ax.set_ylim(0, 1.05)
    ax.legend()

    save_figure(fig, path)


def plot_correctness(df, path):
    """Compare correctly and incorrectly classified test nodes."""

    test_nodes = df[df["test"]].copy()

    if test_nodes.empty:
        return

    means = test_nodes.groupby(
        ["layer", "correct"]
    )["entropy"].mean().unstack()

    means = means.rename(
        columns={
            True: "Correct",
            False: "Incorrect"
        }
    )

    fig, ax = plt.subplots(figsize=(7, 4))

    means.plot(
        kind="bar",
        ax=ax,
        rot=0
    )

    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean normalized entropy")
    ax.set_title("Attention Entropy vs. Prediction Correctness")
    ax.set_ylim(0, 1.05)

    save_figure(fig, path)


def plot_heads(df, path):
    """Compare entropy across attention heads."""

    fig, ax = plt.subplots(figsize=(7, 4))

    for layer, group in df.groupby("layer"):

        means = group.groupby(
            "head"
        )["entropy"].mean()

        ax.plot(
            means.index + 1,
            means.values,
            marker="o",
            label=f"Layer {layer}"
        )

    ax.set_xlabel("Attention head")
    ax.set_ylabel("Mean normalized entropy")
    ax.set_title("Attention Entropy by Head")
    ax.set_ylim(0, 1.05)
    ax.legend()

    save_figure(fig, path)


def plot_model_comparison(df, path):
    """Compare normalized entropy between model variants."""

    # Calculate the mean for each experimental seed
    seed_means = df.groupby(
        ["model", "layer", "seed"]
    )["entropy"].mean()

    means = seed_means.groupby(
        ["model", "layer"]
    ).mean().unstack()

    stds = seed_means.groupby(
        ["model", "layer"]
    ).std().fillna(0).unstack()

    fig, ax = plt.subplots(figsize=(7, 4))

    means.plot(
        kind="bar",
        yerr=stds,
        capsize=4,
        rot=0,
        ax=ax
    )

    ax.set_xlabel("Model")
    ax.set_ylabel("Mean normalized entropy")
    ax.set_title("Attention Entropy Across Models")
    ax.set_ylim(0, 1.1)

    save_figure(fig, path)


def make_plots(df, output_dir):
    """Generate all entropy analysis figures."""

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if df.empty:
        return

    # Generate figures for each dataset and model
    for (dataset, model), group in df.groupby(
        ["dataset", "model"]
    ):

        prefix = f"{dataset}_{model}"

        plot_distribution(
            group,
            output_dir / f"{prefix}_distribution.png"
        )

        plot_degree(
            group,
            output_dir / f"{prefix}_degree.png"
        )

        plot_correctness(
            group,
            output_dir / f"{prefix}_correctness.png"
        )

        plot_heads(
            group,
            output_dir / f"{prefix}_heads.png"
        )

    # Compare models for each dataset
    for dataset, group in df.groupby("dataset"):

        plot_model_comparison(
            group,
            output_dir / f"{dataset}_model_comparison.png"
        )
