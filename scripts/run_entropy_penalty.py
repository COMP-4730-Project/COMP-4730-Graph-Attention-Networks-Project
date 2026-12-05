
import argparse

import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.data import get_dataset
from src.train import run
from src.utils import (
    ROOT,
    load_json,
    get_default_config
)

from analysis.attention import get_attention
from analysis.entropy import penalty


LAMBDAS = [
    -0.05,
    -0.01,
    0.0,
    0.01,
    0.05
]


def get_config(dataset, quick):
    """Load tuned GAT parameters when available."""

    candidates = [
        ROOT / "extension_results" / dataset
        / "configs" / f"best_{dataset}_gat.json",

        ROOT / "configs"
        / f"best_{dataset}_gat.json"
    ]

    if not quick:
        for path in candidates:
            if path.exists():
                print(f"Using configuration: {path}")
                return load_json(path)

    return get_default_config(
        dataset,
        "gat"
    )


def calculate_entropy(model, data):
    """Calculate mean normalized attention entropy."""

    _, attentions = get_attention(
        model,
        data
    )

    return penalty(
        attentions,
        data.num_nodes
    ).item()


def plot_results(summary, output):
    """Plot performance and entropy against lambda."""

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.errorbar(
        summary["lam"],
        summary["accuracy_mean"],
        yerr=summary["accuracy_std"].fillna(0),
        marker="o",
        capsize=4
    )

    ax.set_xlabel("Lambda")
    ax.set_ylabel("Mean test accuracy")
    ax.set_title("Accuracy vs. Entropy Regularization")
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output / "lambda_accuracy.png",
        dpi=300
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.errorbar(
        summary["lam"],
        summary["entropy_mean"],
        yerr=summary["entropy_std"].fillna(0),
        marker="o",
        capsize=4
    )

    ax.set_xlabel("Lambda")
    ax.set_ylabel("Mean normalized entropy")
    ax.set_title("Attention Entropy vs. Lambda")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output / "lambda_entropy.png",
        dpi=300
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.scatter(
        summary["entropy_mean"],
        summary["accuracy_mean"]
    )

    for _, row in summary.iterrows():
        ax.annotate(
            f"lambda={row['lam']}",
            (
                row["entropy_mean"],
                row["accuracy_mean"]
            )
        )

    ax.set_xlabel("Mean normalized entropy")
    ax.set_ylabel("Mean test accuracy")
    ax.set_title("Accuracy vs. Attention Entropy")

    fig.tight_layout()

    fig.savefig(
        output / "entropy_accuracy.png",
        dpi=300
    )

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=[
            "cora",
            "citeseer",
            "pubmed",
            "amazon_photo"
        ]
    )

    parser.add_argument(
        "--quick",
        action="store_true"
    )

    parser.add_argument(
        "--seeds",
        type=int,
        default=5
    )

    args = parser.parse_args()

    dataset = args.dataset

    folder = (
        "penalty_quick"
        if args.quick
        else "penalty_results"
    )

    output = ROOT / folder / dataset

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    if (output / "penalty_runs.csv").exists():
        raise FileExistsError(
            f"Results already exist in {output}. "
            "Back up the directory before rerunning."
        )

    best = get_config(
        dataset,
        args.quick
    )

    seeds = range(
        1 if args.quick else args.seeds
    )

    lambdas = (
        [-0.05, 0.0, 0.05]
        if args.quick
        else LAMBDAS
    )

    results = []

    for lam in lambdas:

        print(f"\nLambda: {lam}", flush=True)

        for seed in seeds:

            config = dict(
                best,
                dataset=dataset,
                model="gat_entropy",
                lam=lam,
                seed=seed,
                log=False,
                return_model=True
            )

            if args.quick:
                config["max_epochs"] = 5

            result = run(config)

            model = result.pop("model_obj")

            device = next(
                model.parameters()
            ).device

            data = get_dataset(
                dataset,
                ROOT / "data",
                seed=seed
            )["data"].to(device)

            entropy = calculate_entropy(
                model,
                data
            )

            result["lam"] = lam
            result["mean_entropy"] = entropy

            results.append(result)

            print(
                f"Seed {seed}: "
                f"test={result['test_metric']:.4f}, "
                f"entropy={entropy:.4f}",
                flush=True
            )

            pd.DataFrame(results).to_csv(
                output / "penalty_runs.csv",
                index=False
            )

            del model
            del data

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    df = pd.DataFrame(results)

    summary = df.groupby("lam").agg(
        accuracy_mean=("test_metric", "mean"),
        accuracy_std=("test_metric", "std"),
        val_mean=("val_metric", "mean"),
        entropy_mean=("mean_entropy", "mean"),
        entropy_std=("mean_entropy", "std"),
        n=("seed", "count")
    ).reset_index()

    summary.to_csv(
        output / "penalty_summary.csv",
        index=False
    )

    plot_results(
        summary,
        output
    )

    print("\nExperiment completed.")

    print(
        summary.to_string(index=False)
    )

    print(
        f"\nResults saved to: {output}"
    )


if __name__ == "__main__":
    main()
