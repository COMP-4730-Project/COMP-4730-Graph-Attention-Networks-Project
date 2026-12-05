
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "cora": "Cora",
    "citeseer": "CiteSeer",
    "pubmed": "PubMed",
    "amazon_photo": "Amazon Photo"
}


def save_figure(fig, output, name):
    fig.tight_layout()

    fig.savefig(
        output / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        output / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_accuracy(df, dataset, output):

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.errorbar(
        df["lam"],
        df["accuracy_mean"] * 100,
        yerr=df["accuracy_std"].fillna(0) * 100,
        marker="o",
        capsize=5,
        linewidth=1.5,
        label="Mean ± SD"
    )

    baseline = df.loc[
        df["lam"] == 0,
        "accuracy_mean"
    ].iloc[0] * 100

    ax.axhline(
        baseline,
        linestyle="--",
        color="gray",
        label="Original GAT"
    )

    ax.set_xlabel("Regularization strength (λ)")
    ax.set_ylabel("Test accuracy (%)")

    ax.set_title(
        f"{dataset}: Accuracy vs. Regularization"
    )

    ax.set_xticks(df["lam"])
    ax.grid(alpha=0.2)
    ax.legend()

    save_figure(fig, output, "lambda_accuracy")


def plot_entropy(df, dataset, output):

    fig, ax = plt.subplots(figsize=(7, 4))

    # Entropy deficit measures deviation from uniform attention
    deficit = 1 - df["entropy_mean"]

    ax.errorbar(
        df["lam"],
        deficit * 100,
        yerr=df["entropy_std"].fillna(0) * 100,
        marker="o",
        capsize=5,
        linewidth=1.5
    )

    ax.set_xlabel("Regularization strength (λ)")
    ax.set_ylabel("Entropy deficit (×100)")

    ax.set_title(
        f"{dataset}: Deviation from Uniform Attention"
    )

    ax.set_xticks(df["lam"])
    ax.grid(alpha=0.2)

    ax.ticklabel_format(
        axis="y",
        style="plain",
        useOffset=False
    )

    save_figure(fig, output, "lambda_entropy_deficit")


def plot_entropy_accuracy(df, dataset, output):

    fig, ax = plt.subplots(figsize=(7, 4.5))

    # Use entropy deficit instead of values close to one
    x = (1 - df["entropy_mean"]) * 100
    y = df["accuracy_mean"] * 100

    scatter = ax.scatter(
        x,
        y,
        c=df["lam"],
        cmap="coolwarm",
        vmin=-0.05,
        vmax=0.05,
        s=65,
        edgecolors="black",
        linewidths=0.5
    )

    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label("Regularization strength (λ)")
    colorbar.set_ticks(sorted(df["lam"].unique()))

    ax.set_xlabel("Entropy deficit (×100)")
    ax.set_ylabel("Mean test accuracy (%)")

    ax.set_title(
        f"{dataset}: Accuracy vs. Attention Entropy"
    )

    ax.xaxis.set_major_formatter(
        ticker.FormatStrFormatter("%.4f")
    )

    ax.margins(0.15)
    ax.grid(alpha=0.2)

    save_figure(fig, output, "entropy_accuracy")


def main():

    for key, name in DATASETS.items():

        source = (
            ROOT / "penalty_results"
            / key
            / "penalty_summary.csv"
        )

        if not source.exists():
            print(f"Missing: {source}")
            continue

        df = pd.read_csv(source)

        df = df.sort_values("lam")

        output = (
            ROOT / "penalty_results"
            / key
            / "improved_figures"
        )

        output.mkdir(
            parents=True,
            exist_ok=True
        )

        plot_accuracy(df, name, output)
        plot_entropy(df, name, output)
        plot_entropy_accuracy(df, name, output)

        print(f"Completed: {name}")
        print(f"Figures saved to: {output}")

    print("\nAll available figures generated.")


if __name__ == "__main__":
    main()
