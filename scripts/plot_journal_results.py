"""Regenerate the journal paper's figures from verified report/run values.

Candidate-order values and the SAE probe scores are transcribed from
``docs/final_report/sections/results.tex`` on ``origin/issue242-final-report``.
Everything else is read from the versioned run files below: the probe
baselines from the final layer-selection runs, the causal forest from
--causal-table, and the offline-ablation, directional and Out-rate figures from
the feature-selection and intervention runs.  The causal forest's raw-axis
control rows have no table in the run, so they are computed from the run's
labeled rows with the same paired test that produced --causal-table (checked
against it before plotting); this needs the project package, so run the script
in the ``capstone`` environment.  This script intentionally does not use the
older pilot ``candidate_order_adoption`` figure.

Figures follow the Neural Computing and Applications artwork rules: each is
drawn at the manuscript's text width (FIG_W) and included at \\linewidth, so the
point sizes below are the printed sizes (8-9 pt); multi-panel figures label
their parts (a), (b), (c); significance is shown by marker fill and bar hatching
as well as color; files are named FigN.pdf after their number in the paper.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from mas_sae.intervention.analysis import tables  # noqa: E402
from mas_sae.intervention.experiment.config import Analysis  # noqa: E402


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
INTERVENTION_MERGE = DEFAULT_CAUSAL_TABLE.parent
ABLATION_TABLE = (
    REPO
    / "results"
    / "feature_selection_intervention_layer25"
    / "20261105T025730344698Z"
    / "causal_proxy_table.csv"
)
LAYER_COMPARISON = (
    REPO / "results" / "layer_selection_mixed_final_001_quick"
    / "20261102T201434082931Z" / "layer_comparison.csv"
)
LAYER_COMPARISON_ATTEMPT1 = (
    REPO / "results" / "layer_selection_mixed_final_001_attempt1_quick"
    / "20261102T230955770186Z" / "layer_comparison.csv"
)
# Run-file names -> names used in the paper. "Fully fine-tuned" is
# exploratory and is not drawn.
PAPER_NAMES = {
    "Raw activations": "Top-10 raw axes",
    "L1 SAE": "L1",
    "Pretrained SAE": "Pretrained",
    "Fine-tuned decoder": "Decoder-adapted",
}
GREEN = "#2e8b57"
INK = "#202124"
MUTED = "#5f6368"
GRID = "#e5e7eb"
BLUE = "#2f6fbb"
ORANGE = "#d65a31"
GRAY = "#8a8f98"

# The sn-jnl text width is 372 pt. Figures are drawn at that width and placed
# at \linewidth, so font sizes here are the sizes on the printed page.
FIG_W = 372 / 72
TICK_PT = 8
LABEL_PT = 9
NOTE_PT = 8


def finish(ax, *, xlabel: str, xlim=None, xticks=None):
    ax.set_xlabel(xlabel, color=INK, fontsize=LABEL_PT)
    ax.tick_params(axis="both", colors=INK, labelsize=TICK_PT, length=0)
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
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.5), sharey=True)
    for ax, letter, (source, source_rows) in zip(axes, "ab", rows.items()):
        for x, (order, (rate, lo, hi, n)) in enumerate(source_rows.items()):
            color = BLUE if order == "A1 first" else ORANGE
            ax.errorbar(x, rate, yerr=[[rate - lo], [hi - rate]], fmt="o",
                        color=color, ecolor=color, capsize=4, markersize=5,
                        linewidth=1.5)
            ax.annotate(f"{rate:.1f}%", (x, rate), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=NOTE_PT,
                        color=INK)
        ax.axhline(50, color=MUTED, linestyle=(0, (4, 3)), linewidth=1)
        ax.set_title(f"({letter}) {source}", loc="left", fontsize=LABEL_PT, color=INK)
        ax.set_xticks([0, 1], ["A1 first", "Critic first"])
        ax.set_ylim(40, 62)
        finish(ax, xlabel="Candidate presentation order", xlim=(-0.45, 1.45),
               xticks=[0, 1])
    axes[0].set_ylabel("Adoption rate (%)", color=INK, fontsize=LABEL_PT)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=BLUE, label="A1 first"),
        plt.Line2D([], [], marker="o", linestyle="", color=ORANGE, label="Critic first"),
    ]
    axes[1].legend(handles=handles, frameon=False, fontsize=NOTE_PT, loc="lower left")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "Fig4.pdf", bbox_inches="tight")
    plt.close(fig)


def _layer_row(path: Path, name: str):
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["name"] == name:
                return (float(row["balanced_accuracy"]), float(row["ci95_lo"]),
                        float(row["ci95_hi"]))
    raise ValueError(f"{name} not found in {path}")


def prediction():
    # The SAE probe scores are pinned to the final report (their probe summary
    # is not part of this branch); raw Layer 25 and the three baselines are
    # read from the final layer-selection runs.
    rows = [
        ("Raw Layer 25", _layer_row(LAYER_COMPARISON, "layer_25"), BLUE),
        ("Custom L1 SAE", (0.773, 0.758, 0.787), ORANGE),
        ("Pretrained SAE", (0.706, 0.690, 0.722), GRAY),
        ("Decoder-adapted SAE", (0.706, 0.690, 0.722), GRAY),
        ("Text-only baseline", _layer_row(LAYER_COMPARISON, "text_only_baseline"), "#b7bcc5"),
        ("Pre-feedback baseline", _layer_row(LAYER_COMPARISON_ATTEMPT1, "layer_25"), "#b7bcc5"),
        ("Metadata baseline", _layer_row(LAYER_COMPARISON, "metadata_baseline"), "#b7bcc5"),
    ]
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(FIG_W, 2.8))
    for yi, (_, (value, low, high), color) in zip(y, rows):
        ax.errorbar(value, yi, xerr=[[value - low], [high - value]],
                    fmt="o", color=color, ecolor=color, capsize=4,
                    markersize=5, linewidth=1.5)
    ax.set_yticks(y, [label for label, *_ in rows])
    ax.axvline(0.5, color=MUTED, linestyle=(0, (4, 3)), linewidth=1)
    finish(ax, xlabel="Validation balanced accuracy", xlim=(0.45, 0.88),
           xticks=[0.5, 0.6, 0.7, 0.8, 0.85])
    fig.tight_layout()
    fig.savefig(OUT / "Fig5.pdf", bbox_inches="tight")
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


def load_raw_axis_rows(source: Path, primary_rows):
    """Targeted-minus-random flip rate for the raw-axis control edits, strata pooled.

    The run tabulates raw axes only by stratum (table_1), so the pooled effects are
    recomputed from the run's labeled rows with ``tables.Outcomes``, the code that
    wrote --causal-table. Its nine primary rows are recomputed first and must match
    that table, so the raw-axis intervals come from the same bootstrap. No Holm
    correction: the raw axes are outside the primary family.
    """
    merge = source.parent
    summary = json.loads((merge / "summary.json").read_text())
    labeled = [json.loads(line) for line in (merge / "labeled_rows.jsonl").open()]
    n_draws = 1 + max(r["draw"] for r in labeled if r["source"] == "random")
    outcomes = tables.Outcomes(labeled, summary["edit_size"], n_draws,
                               Analysis(**summary["analysis_plan"]))
    episodes = outcomes.episodes()
    if len(episodes) != 983:
        raise ValueError(f"Expected 983 analysed episodes in {merge}, found {len(episodes)}")

    def pooled(representation, arm):
        test = outcomes.test(outcomes.targeted(representation, arm, episodes),
                             outcomes.random(representation, arm, episodes), "greater")
        low, high = test["ci95_pp"]
        return round(test["delta_pp"], 1), round(low, 1), round(high, 1)

    run_names = {"L1": "L1 SAE", "Pretrained": "Pretrained SAE",
                 "Decoder-adapted": "Fine-tuned decoder"}
    for sae, arm, delta, low, high, _ in primary_rows:
        if pooled(run_names[sae], arm) != (delta, low, high):
            raise ValueError(f"Recomputed {sae} {arm} does not match {source}")
    return [("Raw axes", arm, *pooled("Raw activations", arm))
            for arm in ("decrease", "increase", "both")]


def causal(source: Path):
    rows = load_causal_rows(source)
    raw_rows = load_raw_axis_rows(source, rows)
    # The raw-axis rows sit below a divider, one row-gap apart from the nine
    # primary tests, so they do not read as members of the Holm family.
    y_raw = np.arange(len(raw_rows))[::-1]
    y = y_raw.max() + 2 + np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(FIG_W, 4.3))
    for yi, (_, arm, delta, low, high) in zip(y_raw, raw_rows):
        ax.errorbar(delta, yi, xerr=[[delta - low], [high - delta]], fmt="s",
                    color=GRAY, ecolor=GRAY, capsize=3, markersize=5,
                    linewidth=1.4)
    ax.axhline(y_raw.max() + 1, color=MUTED, linewidth=0.6, linestyle=":")
    for yi, (sae, arm, delta, low, high, p) in zip(y, rows):
        # Significance is carried by marker fill (filled vs hollow) as well as
        # color, so it survives grayscale printing and color-vision deficiency.
        significant = p < 0.05
        color = ORANGE if significant else BLUE
        ax.errorbar(delta, yi, xerr=[[delta - low], [high - delta]], fmt="o",
                    color=color, ecolor=color, capsize=3, markersize=5,
                    linewidth=1.4, markerfacecolor=color if significant else "white")
        ax.annotate(f"p={p:.3f}", (high, yi), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=NOTE_PT,
                    color=INK)
    labels = [f"{label}: {arm}" for label, arm, *_ in rows + raw_rows]
    ax.set_yticks(np.concatenate([y, y_raw]), labels)
    ax.axvline(0, color=MUTED, linewidth=1)
    finish(ax, xlabel="Targeted minus random flip rate (percentage points)",
           xlim=(-2.5, 6.5), xticks=[-2, 0, 2, 4, 6])
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=ORANGE,
                   label="Holm-significant"),
        plt.Line2D([], [], marker="o", linestyle="", color=BLUE,
                   markerfacecolor="white", label="Not significant"),
        plt.Line2D([], [], marker="s", linestyle="", color=GRAY,
                   label="Raw-axis control"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=NOTE_PT, ncol=3,
              loc="upper center", bbox_to_anchor=(0.5, -0.17),
              columnspacing=1.0, handletextpad=0.3)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(OUT / "Fig7.pdf", bbox_inches="tight")
    plt.close(fig)


def _parse_interval(text: str):
    """'+1.8 [+0.4, +3.3]' or '[-0.56, 0.21]' -> floats."""
    text = text.replace("+", "")
    if text.startswith("["):
        low, high = text.strip("[]").split(", ")
        return float(low), float(high)
    value, interval = text.split(" [")
    low, high = interval.rstrip("]").split(", ")
    return float(value), float(low), float(high)


def feature_ablation():
    """Offline ablation: change in probe-predicted acceptance, targeted vs random."""
    rows = []
    with ABLATION_TABLE.open(newline="") as handle:
        for raw in csv.DictReader(handle):
            if raw["Experiment"] not in PAPER_NAMES:
                continue
            if raw["Condition"] not in ("Random ablation", "Targeted ablation"):
                continue
            low, high = _parse_interval(raw["95% CI for Δ"])
            rows.append((PAPER_NAMES[raw["Experiment"]], raw["Condition"].split()[0].lower(),
                         float(raw["Δ vs. SAE Control (pp)"]), low, high))
    if len(rows) != 8:
        raise ValueError(f"Expected 8 ablation rows in {ABLATION_TABLE}, found {len(rows)}")
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(FIG_W, 3.2))
    for yi, (_, kind, delta, low, high) in zip(y, rows):
        color = ORANGE if kind == "targeted" else GRAY
        ax.errorbar(delta, yi, xerr=[[delta - low], [high - delta]], fmt="o",
                    color=color, ecolor=color, capsize=3, markersize=5, linewidth=1.4)
        ax.annotate(f"{delta:+.1f}", (delta, yi), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=NOTE_PT, color=INK,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.set_yticks(y, [f"{name}: {kind}" for name, kind, *_ in rows])
    ax.axvline(0, color=MUTED, linewidth=1)
    finish(ax, xlabel="Change in probe-predicted acceptance vs. no ablation\n(percentage points)",
           xlim=(-44, 4), xticks=[-40, -30, -20, -10, 0])
    fig.tight_layout()
    fig.savefig(OUT / "Fig6.pdf", bbox_inches="tight")
    plt.close(fig)


def directional():
    """Targeted-minus-random flip rate separately for each baseline decision."""
    source = INTERVENTION_MERGE / "table_1.csv"
    keep = ("L1 SAE", "Pretrained SAE", "Fine-tuned decoder")
    panels = {"adoption → retention": [], "retention → adoption": []}
    with source.open(newline="") as handle:
        for raw in csv.DictReader(handle):
            if raw["Representation"] not in keep:
                continue
            delta, low, high = _parse_interval(raw["Δ (pp) [95% CI]"])
            panels[raw["Stratum (baseline → target)"]].append(
                (PAPER_NAMES[raw["Representation"]], raw["Arm"], int(raw["N"]),
                 delta, low, high, float(raw["p (Holm)"])))
    colors = {"L1": ORANGE, "Pretrained": BLUE, "Decoder-adapted": GREEN}
    # Arms keep the same order in both strata (decrease the stored decision's
    # features, increase the opposite decision's, both), so the panels share
    # one set of row labels.
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.4), sharex=True, sharey=True)
    for ax, letter, (stratum, rows) in zip(axes, "ab", panels.items()):
        if len(rows) != 9:
            raise ValueError(f"Expected 9 rows for {stratum} in {source}, found {len(rows)}")
        y = np.arange(len(rows))[::-1]
        for yi, (name, _, _, delta, low, high, p) in zip(y, rows):
            color = colors[name]
            ax.errorbar(delta, yi, xerr=[[delta - low], [high - delta]], fmt="o",
                        color=color, ecolor=color, capsize=3, markersize=5,
                        linewidth=1.4, markerfacecolor=color if p < 0.05 else "white")
        ax.set_yticks(y, [f"{name}: {arm.split()[0]}" for name, arm, *_ in rows])
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.set_title(f"({letter}) {stratum.capitalize()}\nn = {rows[0][2]}", loc="left",
                     fontsize=LABEL_PT, color=INK)
        finish(ax, xlabel="", xlim=(-4.5, 7), xticks=[-4, -2, 0, 2, 4, 6])
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=INK, label="Holm-significant (within SAE)"),
        plt.Line2D([], [], marker="o", linestyle="", color=INK, markerfacecolor="white",
                   label="Not significant"),
    ]
    fig.tight_layout(rect=[0, 0.12, 1, 1], w_pad=1.0)
    # One x-axis label centered under both panels, then the legend below it.
    left = axes[0].get_position().x0
    right = axes[1].get_position().x1
    fig.text((left + right) / 2, 0.075, "Targeted minus random flip rate (percentage points)",
             ha="center", va="center", fontsize=LABEL_PT, color=INK)
    fig.legend(handles=handles, frameon=False, fontsize=NOTE_PT, ncol=2, loc="lower center",
               bbox_to_anchor=((left + right) / 2, -0.01))
    fig.savefig(OUT / "Fig9.pdf", bbox_inches="tight")
    plt.close(fig)


def out_rate():
    """Share of answers labeled Out under targeted and random edits."""
    source = INTERVENTION_MERGE / "label_counts.csv"
    rates = {}
    with source.open(newline="") as handle:
        for raw in csv.DictReader(handle):
            if raw["kind"] != "edit" or raw["representation"] not in PAPER_NAMES:
                continue
            total = sum(int(raw[k]) for k in ("adoption", "retention", "agreement", "out"))
            rates[(PAPER_NAMES[raw["representation"]], raw["arm"], raw["source"])] = (
                100 * int(raw["out"]) / total)
    names = ["L1", "Pretrained", "Decoder-adapted", "Top-10 raw axes"]
    arms = ["decrease", "increase", "both"]
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 2.6), sharey=True)
    x = np.arange(len(names))
    width = 0.38
    # Random bars are hatched so the two edit types differ by pattern as well
    # as by color.
    styles = [(-width / 2, "random", "#c4c8ce", "////"), (width / 2, "targeted", BLUE, None)]
    for ax, letter, arm in zip(axes, "abc", arms):
        for offset, kind, color, hatch in styles:
            values = [rates[(name, arm, kind)] for name in names]
            ax.bar(x + offset, values, width, color=color, label=f"{kind} edit",
                   hatch=hatch, edgecolor=MUTED if hatch else color, linewidth=0.6)
        ax.set_title(f"({letter}) {arm.capitalize()} arm", loc="left", fontsize=LABEL_PT, color=INK)
        ax.set_xticks(x, ["L1", "Pretrained", "Decoder-adapted", "Raw axes"],
                      rotation=40, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="both", colors=INK, labelsize=TICK_PT, length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Answers labeled Out (%)", color=INK, fontsize=LABEL_PT)
    axes[0].legend(frameon=False, fontsize=NOTE_PT, loc="upper left")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(OUT / "Fig8.pdf", bbox_inches="tight")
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
    feature_ablation()
    directional()
    out_rate()


if __name__ == "__main__":
    main()
