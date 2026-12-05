
import argparse

import numpy as np
import pandas as pd
import torch

from src.data import get_dataset
from src.data_extra import EXTRA
from src.train import run
from src.tune import run_search

from src.utils import (
    ROOT,
    load_json,
    get_default_config
)

from analysis.attention import get_attention
from analysis.entropy import node_entropy
from analysis.plots import make_plots

from analysis.statistics import (
    summarize_results,
    paired_tests,
    summarize_entropy,
    entropy_correlations
)


CITATION = [
    "cora",
    "citeseer",
    "pubmed"
]

DATASETS = CITATION + list(EXTRA) + ["ppi"]

MODELS = [
    "gcn",
    "gat",
    "gatv2",
    "constgat"
]


def collect_entropy(model, data, dataset, name, seed):
    """Extract node-level attention entropy."""

    logits, attentions = get_attention(
        model,
        data
    )

    correct = (
        logits.argmax(dim=1) == data.y
    )

    frames = []

    for layer, (edge_index, alpha) in enumerate(
        attentions,
        start=1
    ):

        if alpha.ndim == 1:
            alpha = alpha.unsqueeze(1)

        entropy, normalized, degree, valid = (
            node_entropy(
                edge_index,
                alpha,
                data.num_nodes
            )
        )

        if not valid.any():
            continue

        # Verify the uniform attention baseline
        if name == "constgat":

            assert torch.allclose(
                normalized[valid],
                torch.ones_like(normalized[valid]),
                atol=1e-5
            )

        nodes = (
            valid.nonzero()
            .flatten()
            .cpu()
            .numpy()
        )

        heads = alpha.size(1)

        frame = pd.DataFrame({

            "dataset": dataset,
            "model": name,
            "seed": seed,
            "layer": layer,

            "node": np.repeat(
                nodes,
                heads
            ),

            "head": np.tile(
                np.arange(heads),
                len(nodes)
            ),

            "entropy": (
                normalized[valid]
                .cpu()
                .numpy()
                .flatten()
            ),

            "bits": (
                entropy[valid]
                .cpu()
                .numpy()
                .flatten()
            ),

            "degree": np.repeat(
                degree[valid].cpu().numpy(),
                heads
            ),

            "test": np.repeat(
                data.test_mask[valid].cpu().numpy(),
                heads
            ),

            "correct": np.repeat(
                correct[valid].cpu().numpy(),
                heads
            )
        })

        frames.append(frame)

    return frames


def select_config(dataset, model, args, output):
    """Select or tune the model configuration."""

    existing = (
        ROOT / "configs"
        / f"best_{dataset}_{model}.json"
    )

    # Reuse teammate's tuned citation configurations
    if (
        dataset in CITATION
        and model in ["gcn", "gat"]
        and existing.exists()
        and not args.quick
        and not args.no_tune
        and not args.budget
    ):

        print(
            f"Using existing configuration: {existing.name}"
        )

        return load_json(existing)

    # Skip tuning when testing the pipeline
    if args.no_tune:

        return get_default_config(
            dataset,
            model
        )

    if args.quick:
        n_configs = 2
        tuning_seeds = [0]
        epochs = 5

    elif args.budget:
        n_configs = 5
        tuning_seeds = [10, 11]
        epochs = 100

    else:
        n_configs = 20
        tuning_seeds = [0, 1, 2]
        epochs = None

    print(
        f"Tuning {model} on {dataset}",
        flush=True
    )

    best = run_search(
        dataset=dataset,
        model=model,
        n_configs=n_configs,
        seeds=tuning_seeds,
        final_seeds=[],
        max_epochs=epochs,
        root=ROOT / "data",
        results_dir=output,
        configs_dir=output / "configs"
    )

    return best


def run_experiment(args):

    dataset = args.dataset

    # Keep preliminary results separate
    if args.quick:
        folder = "extension_quick"

    elif args.budget:
        folder = "extension_budget"

    else:
        folder = "extension_results"

    output = ROOT / folder / dataset

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    # Avoid mixing outputs from different settings
    if (output / "results.csv").exists():
        raise FileExistsError(
            f"Results already exist in {output}. "
            "Rename or back up that folder before rerunning."
        )

    if args.quick:
        seeds = range(2)
        entropy_seeds = range(1)

    elif args.budget:
        seeds = range(5)
        entropy_seeds = range(3)

    else:
        seeds = range(10)
        entropy_seeds = range(5)

    results = []
    observations = []

    print("=" * 60)
    print(f"Dataset: {dataset}")
    print(f"Models: {', '.join(args.models)}")
    print(f"Output: {output}")
    print("=" * 60)

    for name in args.models:

        print(
            f"\nTraining model: {name}",
            flush=True
        )

        best = select_config(
            dataset,
            name,
            args,
            output
        )

        for seed in seeds:

            extract = (
                name != "gcn"
                and dataset != "ppi"
                and seed in entropy_seeds
            )

            config = dict(
                best,
                dataset=dataset,
                model=name,
                seed=seed,
                log=False,
                return_model=extract
            )

            if args.quick:
                config["max_epochs"] = 5

            elif args.budget:
                config["max_epochs"] = 100

            result = run(config)

            trained_model = result.pop(
                "model_obj",
                None
            )

            results.append(result)

            print(
                f"Seed {seed}: "
                f"val={result['val_metric']:.4f}, "
                f"test={result['test_metric']:.4f}, "
                f"time={result['train_time_s']:.2f}s",
                flush=True
            )

            # Save performance results after every run
            pd.DataFrame(results).to_csv(
                output / "results.csv",
                index=False
            )

            if trained_model is None:
                continue

            device = next(
                trained_model.parameters()
            ).device

            data = get_dataset(
                dataset,
                ROOT / "data",
                seed=seed
            )["data"].to(device)

            frames = collect_entropy(
                trained_model,
                data,
                dataset,
                name,
                seed
            )

            observations.extend(frames)

            del trained_model
            del data

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Save classification performance statistics
    results_df = pd.DataFrame(results)

    summary = summarize_results(
        results_df,
        output
    )

    paired_tests(
        results_df,
        output
    )

    # Save attention entropy results
    if observations:

        entropy_df = pd.concat(
            observations,
            ignore_index=True
        )

        entropy_df.to_csv(
            output / "entropy_nodes.csv.gz",
            index=False
        )

        summarize_entropy(
            entropy_df,
            output
        )

        entropy_correlations(
            entropy_df,
            output
        )

        make_plots(
            entropy_df,
            output / "figures"
        )

    print("\n" + "=" * 60)
    print("Experiment completed.")
    print("=" * 60)

    print(summary.to_string(index=False))

    print(
        f"\nResults saved to: {output}"
    )


def main():

    parser = argparse.ArgumentParser(
        description="Run GAT extension experiments."
    )

    parser.add_argument(
        "--dataset",
        choices=DATASETS,
        required=True
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODELS,
        default=MODELS
    )

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument(
        "--quick",
        action="store_true",
        help="Run a small pipeline test."
    )

    mode.add_argument(
        "--budget",
        action="store_true",
        help="Run reduced-budget experiments."
    )

    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Use default hyperparameters."
    )

    args = parser.parse_args()

    run_experiment(args)


if __name__ == "__main__":
    main()
