
"""Regenerate entropy correlations without retraining models."""

from pathlib import Path
from datetime import datetime
import shutil

import pandas as pd

from analysis.statistics import entropy_correlations


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "extension_results"

DATASETS = [
    "cora",
    "citeseer",
    "pubmed",
    "amazon_photo",
    "amazon_computers",
    "coauthor_cs",
    "coauthor_physics",
]


def main():

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    backup = (
        ROOT / "analysis_backups"
        / f"entropy_correlations_{timestamp}"
    )

    backup.mkdir(parents=True, exist_ok=True)

    staging = backup / "regenerated"
    staging.mkdir()

    # Generate and validate all seven datasets first.
    for dataset in DATASETS:

        folder = RESULTS / dataset
        source = folder / "entropy_nodes.csv.gz"
        original = folder / "entropy_correlations.csv"

        print(f"\nProcessing {dataset}...")

        if not source.is_file():
            raise FileNotFoundError(source)

        # Preserve the original correlation results.
        if original.exists():
            target = backup / dataset
            target.mkdir(exist_ok=True)
            shutil.copy2(original, target / original.name)

        df = pd.read_csv(source)

        output = staging / dataset
        output.mkdir()

        correlations = entropy_correlations(df, output)

        constgat = correlations[
            correlations["model"] == "constgat"
        ]

        assert len(constgat) == 10, (
            f"{dataset}: unexpected Const-GAT group count"
        )

        assert constgat[
            ["degree_rho", "correctness_rho"]
        ].isna().all().all()

        print("Correlation rows:", len(correlations))
        print("Const-GAT rows:", len(constgat))
        print("Const-GAT correlations: undefined")
        print("[OK]")

        del df

    # Replace active results only after all datasets pass.
    for dataset in DATASETS:

        shutil.copy2(
            staging / dataset / "entropy_correlations.csv",
            RESULTS / dataset / "entropy_correlations.csv"
        )

    print("\nAll seven datasets updated successfully.")
    print("Original files backed up to:", backup)


if __name__ == "__main__":
    main()
