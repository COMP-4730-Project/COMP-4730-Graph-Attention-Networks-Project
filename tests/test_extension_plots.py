
import pandas as pd

from analysis.plots import (
    plot_distribution,
    plot_degree,
    plot_correctness,
    plot_heads,
    plot_model_comparison,
    make_plots
)


def make_test_results():
    rows = []

    for model in ["gat", "gatv2", "constgat"]:

        for seed in range(2):

            for layer in [1, 2]:

                for node in range(20):

                    for head in range(2):

                        if model == "constgat":
                            entropy = 1.0
                        elif model == "gat":
                            entropy = 0.7 + node * 0.01
                        else:
                            entropy = 0.6 + node * 0.01

                        rows.append({
                            "dataset": "cora",
                            "model": model,
                            "seed": seed,
                            "layer": layer,
                            "node": node,
                            "head": head,
                            "entropy": entropy,
                            "degree": node + 2,
                            "test": True,
                            "correct": node % 3 != 0
                        })

    return pd.DataFrame(rows)


def test_distribution(tmp_path):

    df = make_test_results()
    path = tmp_path / "distribution.png"

    plot_distribution(df, path)

    assert path.exists()
    assert path.stat().st_size > 0


def test_degree(tmp_path):

    df = make_test_results()
    path = tmp_path / "degree.png"

    plot_degree(df, path)

    assert path.exists()
    assert path.stat().st_size > 0


def test_correctness(tmp_path):

    df = make_test_results()
    path = tmp_path / "correctness.png"

    plot_correctness(df, path)

    assert path.exists()
    assert path.stat().st_size > 0


def test_heads(tmp_path):

    df = make_test_results()
    path = tmp_path / "heads.png"

    plot_heads(df, path)

    assert path.exists()
    assert path.stat().st_size > 0


def test_model_comparison(tmp_path):

    df = make_test_results()
    path = tmp_path / "comparison.png"

    plot_model_comparison(df, path)

    assert path.exists()
    assert path.stat().st_size > 0


def test_make_plots(tmp_path):

    df = make_test_results()

    make_plots(df, tmp_path)

    # Four figures per model
    for model in ["gat", "gatv2", "constgat"]:

        for kind in [
            "distribution",
            "degree",
            "correctness",
            "heads"
        ]:

            path = tmp_path / f"cora_{model}_{kind}.png"

            assert path.exists()

    assert (
        tmp_path / "cora_model_comparison.png"
    ).exists()

    assert len(list(tmp_path.glob("*.png"))) == 13


def test_empty_results(tmp_path):

    df = pd.DataFrame()

    make_plots(df, tmp_path)

    assert len(list(tmp_path.glob("*.png"))) == 0
