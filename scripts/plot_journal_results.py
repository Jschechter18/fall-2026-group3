"""Regenerate the final journal Results figures from verified report/run values.

Candidate-order and prediction summaries are transcribed from
``docs/final_report/sections/results.tex`` on
``origin/issue242-final-report``.  The causal forest is loaded directly from
the versioned primary-run CSV passed by --causal-table.  This script
intentionally does not use the older pilot ``candidate_order_adoption`` figure.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


OUT = Path(__file__).resolve().parents[1] / "docs" / "journal_paper"
REPO = OUT.parents[1]
DEFAULT_CAUSAL_TABLE = (
    REPO
    / "results"
    / "intervention_layer25"
    / "20261106T000808809026Z-02871d677287"
    / "merge"
    / "table_P_primary.csv"
)
INK = "#202124"
MUTED = "#5f6368"
GRID = "#e5e7eb"
BLUE = "#2f6fbb"
ORANGE = "#d65a31"
GRAY = "#8a8f98"


def finish(ax, *, xlabel: str, xlim=None, xticks=None):
    ax.set_xlabel(xlabel, color=INK)
    ax.tick_params(axis="both", colors=INK, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    if xlim:
        ax.set_xlim(*xlim)
    if xticks is not None:
        ax.set_xticks(xticks)


def candidate_order():
    # Final Claude-labeled binary collection; Wilson intervals from the report.
    # No episode-level source table for this source/order breakdown is present
    # in the journal branch, so these values remain explicitly pinned to the
    # final-report table.
    rows = {
        "MuSiQue": {
            "A1 first": (50.6, 49.4, 51.8, 6840),
            "Critic first": (57.1, 55.9, 58.2, 7044),
        },
        "Synthetic": {
            "A1 first": (53.2, 52.3, 54.1, 10762),
            "Critic first": (45.1, 44.2, 46.1, 10878),
        },
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    for ax, (source, source_rows) in zip(axes, rows.items()):
        for x, (order, (rate, lo, hi, n)) in enumerate(source_rows.items()):
            color = BLUE if order == "A1 first" else ORANGE
            ax.errorbar(x, rate, yerr=[[rate - lo], [hi - rate]], fmt="o",
                        color=color, ecolor=color, capsize=4, markersize=6,
                        linewidth=1.8)
            ax.annotate(f"{rate:.1f}%", (x, rate), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=8,
                        color=INK)
        ax.axhline(50, color=MUTED, linestyle=(0, (4, 3)), linewidth=1)
        ax.set_title(source, loc="left", fontsize=10, color=INK)
        ax.set_xticks([0, 1], ["A1 first", "Critic first"])
        ax.set_ylim(40, 62)
        finish(ax, xlabel="Candidate presentation order", xlim=(-0.45, 1.45),
               xticks=[0, 1])
    axes[0].set_ylabel("Adoption rate among binary episodes (%)", color=INK)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=BLUE, label="A1 first"),
        plt.Line2D([], [], marker="o", linestyle="", color=ORANGE, label="Critic first"),
    ]
    axes[1].legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "candidate_order_final.pdf", bbox_inches="tight")
    plt.close(fig)


def prediction():
    # Reported probe metrics; the underlying probe summary is not part of this
    # journal branch, so these values remain explicitly pinned to the report.
    labels = ["Raw Layer 25", "Custom L1 SAE", "Pretrained SAE",
              "Decoder-adapted SAE", "Text-only baseline",
              "Pre-feedback baseline"]
    values = np.array([0.843, 0.773, 0.706, 0.706, 0.623, 0.597])
    lows = np.array([0.830, 0.758, 0.690, 0.690, np.nan, np.nan])
    highs = np.array([0.856, 0.787, 0.722, 0.722, np.nan, np.nan])
    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(6.8, 3.1))
    colors = [BLUE, ORANGE, GRAY, GRAY, "#b7bcc5", "#b7bcc5"]
    for yi, value, low, high, color in zip(y, values, lows, highs, colors):
        if np.isfinite(low):
            ax.errorbar(value, yi, xerr=[[value - low], [high - value]],
                        fmt="o", color=color, ecolor=color, capsize=4,
                        markersize=6, linewidth=1.8)
        else:
            ax.plot(value, yi, marker="s", color=color, markersize=6)
        ax.annotate(f"{value:.3f}", (value, yi), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8,
                    color=INK)
    ax.set_yticks(y, labels)
    ax.axvline(0.5, color=MUTED, linestyle=(0, (4, 3)), linewidth=1)
    finish(ax, xlabel="Validation balanced accuracy", xlim=(0.45, 0.88),
           xticks=[0.5, 0.6, 0.7, 0.8, 0.85])
    fig.tight_layout()
    fig.savefig(OUT / "prediction_performance.pdf", bbox_inches="tight")
    plt.close(fig)


def load_causal_rows(source: Path):
    """Load and validate the nine prespecified comparisons from the run CSV."""
    if not source.is_file():
        raise FileNotFoundError(
            f"Causal source table not found: {source}. "
            "Refusing to generate a figure from stale copied values."
        )

    representation_names = {
        "L1 SAE": "L1",
        "Pretrained SAE": "Pretrained",
        "Fine-tuned decoder": "Decoder-adapted",
    }
    rows = []
    with source.open(newline="") as handle:
        for raw in csv.DictReader(handle):
            if raw["Representation"] not in representation_names:
                raise ValueError(f"Unexpected representation in {source}: {raw}")
            interval = raw["Δ (pp) [95% CI]"].replace("+", "")
            delta_text, ci_text = interval.split(" [")
            low_text, high_text = ci_text.rstrip("]").split(", ")
            rows.append(
                (
                    representation_names[raw["Representation"]],
                    raw["Arm"],
                    float(delta_text),
                    float(low_text),
                    float(high_text),
                    float(raw["p (Holm)"]),
                )
            )

    if len(rows) != 9:
        raise ValueError(f"Expected 9 causal rows in {source}, found {len(rows)}")
    if {row[0] for row in rows} != {"L1", "Pretrained", "Decoder-adapted"}:
        raise ValueError(f"Causal source is missing an SAE family: {source}")
    if any(float(raw_n) != 983 for raw_n in _read_column(source, "N")):
        raise ValueError(f"Causal source has a non-983 analysis count: {source}")
    return rows


def _read_column(source: Path, column: str):
    with source.open(newline="") as handle:
        return [row[column] for row in csv.DictReader(handle)]


def causal(source: Path):
    rows = load_causal_rows(source)
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    for yi, (sae, arm, delta, low, high, p) in zip(y, rows):
        significant = p < 0.05
        color = ORANGE if significant else BLUE
        ax.errorbar(delta, yi, xerr=[[delta - low], [high - delta]], fmt="o",
                    color=color, ecolor=color, capsize=3, markersize=5,
                    linewidth=1.6)
        ax.annotate(f"p={p:.3f}", (high, yi), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=7.5,
                    color=INK)
    labels = [f"{sae}: {arm}" for sae, arm, *_ in rows]
    ax.set_yticks(y, labels)
    ax.axvline(0, color=MUTED, linewidth=1)
    finish(ax, xlabel="Targeted minus random flip rate (percentage points)",
           xlim=(-2.5, 5.6), xticks=[-2, 0, 2, 4])
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=ORANGE,
                   label="Holm-significant"),
        plt.Line2D([], [], marker="o", linestyle="", color=BLUE,
                   label="Not significant"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=8, ncol=2,
              loc="lower center", bbox_to_anchor=(0.5, -0.18),
              columnspacing=1.0, handletextpad=0.3)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(OUT / "causal_effects_final.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--causal-table",
        type=Path,
        default=DEFAULT_CAUSAL_TABLE,
        help="Versioned CSV containing the nine primary intervention comparisons.",
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    candidate_order()
    prediction()
    causal(args.causal_table)


if __name__ == "__main__":
    main()
