#!/usr/bin/env python3
"""Convergence graphs for the jerk comparison (output of train_models.py).

Produces, in <results>/plots/:
  training_convergence.png   validation score and training loss vs epoch for
                             the "without" and "with" models (median over
                             seeds, shaded min-max band).
  validation_terms.png       each validation loss term vs epoch (label, path
                             tracking, jerk, limits) plus the v2 pair penalty.
  optimiser_convergence.png  how fast the constrained optimiser converges
                             from each of the three starting guesses (NN
                             "without", NN "with", IK baseline): cumulative
                             share of test tasks solved vs iterations and vs
                             seconds, for all and for jerk-prone tasks.

Can be run while training is still going: it plots whatever history exists.

python3 plot_convergence.py --results results/jerk_comparison
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLOURS = {"without": "#2f6db3", "with": "#d0632b", "ik_baseline": "#5a8f3c"}
NAMES = {"without": "NN without v2 jerk cases", "with": "NN with v2 jerk cases",
         "ik_baseline": "IK warm start (baseline)"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_histories(folder: Path) -> dict[str, list[dict[str, np.ndarray]]]:
    runs: dict[str, list[dict[str, np.ndarray]]] = {}
    for file in sorted(folder.glob("*_seed*.csv")):
        model = file.stem.rsplit("_seed", 1)[0]
        rows = read_csv(file)
        if rows:
            runs.setdefault(model, []).append({k: np.array([float(r[k]) for r in rows]) for k in rows[0]})
    return runs


def band(ax, runs, key, model, label=None) -> None:
    """Median over seeds with min-max band, on a common epoch grid."""
    length = min(len(r["epoch"]) for r in runs)
    epochs = runs[0]["epoch"][:length]
    values = np.vstack([r[key][:length] for r in runs])
    ax.plot(epochs, np.median(values, axis=0), color=COLOURS[model], label=label or NAMES[model])
    ax.fill_between(epochs, values.min(axis=0), values.max(axis=0), color=COLOURS[model], alpha=0.18, lw=0)


def plot_training(histories, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for model in ("without", "with"):
        if model not in histories:
            continue
        runs = histories[model]
        band(axes[0], runs, "val_score", model, f"{NAMES[model]} ({len(runs)} seeds)")
        band(axes[1], runs, "train_loss", model)
        best = [r["epoch"][np.argmin(r["val_score"])] for r in runs]
        for b in best:
            axes[0].axvline(b, color=COLOURS[model], lw=0.6, ls=":", alpha=0.7)
    axes[0].set_title("Validation score (shared terms; lower is better)\ndotted lines: best epoch per seed")
    axes[1].set_title("Training loss (includes pair penalty for 'with')")
    for ax in axes:
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3, which="both")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_terms(histories, out: Path) -> None:
    names = [("label", "Label error (scaled MSE)"), ("fk", "Path tracking error (m²)"),
             ("jerk", "Jerk (scaled)"), ("limits", "Limit violations")]
    terms = ([(f"val_{k}", f"Validation: {t}") for k, t in names] +
             [(f"train_{k}", f"Training: {t}") for k, t in names] +
             [("train_pair", "v2 pair penalty (training, 'with' only)"),
              ("max_grad_norm", "Max gradient norm per 10 epochs\n(before clipping)")])
    columns = 5
    rows_n = -(-len(terms) // columns)
    fig, axes = plt.subplots(rows_n, columns, figsize=(4.2 * columns, 3.8 * rows_n))
    axes = axes.ravel()
    for ax in axes[len(terms):]:
        ax.axis("off")
    for ax, (key, title) in zip(axes, terms):
        for model in ("without", "with"):
            runs = [r for r in histories.get(model, []) if key in r]
            if runs and not (key == "train_pair" and model == "without"):
                band(ax, runs, key, model)
        ax.set_title(title)
        ax.set_xlabel("epoch")
        if ax.has_data() and np.all([l.get_ydata().min() > 0 for l in ax.get_lines()]):
            ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_optimiser(rows: list[dict[str, str]], out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row_index, subset in enumerate(("all", "jerk_prone")):
        selected = [r for r in rows if subset == "all" or r["jerk_prone"] == "True"]
        for col, (key, xlabel) in enumerate((("refine_iterations", "optimiser iterations"),
                                             ("refine_seconds", "solve time (s)"))):
            ax = axes[row_index, col]
            for model in ("without", "with", "ik_baseline"):
                model_rows = [r for r in selected if r["model"] == model]
                if not model_rows:
                    continue
                # Unsolved tasks never reach the curve's top.
                values = np.sort([float(r[key]) for r in model_rows if r["refined_valid"] == "1.0"])
                share = np.arange(1, len(values) + 1) / len(model_rows)
                ax.step(values, share, where="post", color=COLOURS[model],
                        label=f"{NAMES[model]} (median {np.median(values):.3g})")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("share of test tasks solved")
            # sample_ids repeat across combined datasets, so count (source, sample_id) pairs
            count = len({(r.get("source", ""), r["sample_id"]) for r in selected})
            ax.set_title(f"{'All' if subset == 'all' else 'Jerk-prone'} test tasks ({count})")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Optimiser convergence from each starting guess (further left = converges faster)")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    out = args.results / "plots"
    out.mkdir(parents=True, exist_ok=True)
    histories = load_histories(args.results / "history")
    made = []
    if histories:
        plot_training(histories, out / "training_convergence.png")
        plot_terms(histories, out / "validation_terms.png")
        made += ["training_convergence.png", "validation_terms.png"]
    per_sample = args.results / "test_per_sample.csv"
    if per_sample.exists():
        plot_optimiser(read_csv(per_sample), out / "optimiser_convergence.png")
        made.append("optimiser_convergence.png")
    print("written:", ", ".join(made) if made else "nothing yet (no history or test results)")


if __name__ == "__main__":
    main()
