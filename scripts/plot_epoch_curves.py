#!/usr/bin/env python3
"""Figure 1 of the paper: order task and order sensitivity over training epochs.

    python scripts/plot_epoch_curves.py --out epoch_curves.pdf

One row per dataset. Columns: AUROC of the order task with its 95% CI (filled: the lower
limit is above 0.5), median |dz| of the wall-motion BiGRU under shuffling, and its change
in macro-F1 (mean of 20 permutations). Shaded: range of the selected epochs; dashed: e*,
the first epoch at which the order task is passed. Lines only connect points.

Reads ``runs/<dataset>/analysis/{order_epoch_curve,epoch_curve,supplement}``; with
``--results`` it reads the published tables in ``results/<dataset>/`` instead.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"hmcqu": "HMC-QU", "segrwma": "SegRWMA"}
TITLES = [
    "Order task: AUROC (95% CI)",
    r"RWMA: median $|\Delta z|$",
    "RWMA: change in macro-F1",
]
LINE, INK, MUTED, BAND = "#257de0", "#191919", "#666666", "#e6e6e6"
MM = 1 / 25.4
WIDTH, LEFT, RIGHT, TOP, BOTTOM = 122.0, 12.5, 2.2, 4.0, 6.8  # mm
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.rm": "Liberation Sans",
    "font.size": 6.5,
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
    "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5,
    "pdf.fonttype": 42,
}


def read(folder: Path) -> dict:
    """Curves of one dataset; the three curves must have the same epochs."""
    order = pd.read_csv(folder / "order_epoch_curve" / "groups.csv")
    order = order[order["group"] == "reference"].set_index("epoch")
    dz = pd.read_csv(folder / "epoch_curve" / "logit_change_pooled.csv")
    dz = dz[dz["perturbation"] == "shuffled"].set_index("epoch")["median_abs_dz"]
    f1 = pd.read_csv(folder / "epoch_curve" / "contrasts.csv")
    f1 = f1[(f1["perturbation"] == "shuffled") & (f1["metric"] == "macro_f1")]
    f1 = f1.set_index("epoch")["diff"]
    if not (order.index.equals(dz.index) and order.index.equals(f1.index)):
        raise SystemExit(f"{folder}: the curves do not have the same epochs")
    selected = pd.read_csv(folder / "supplement" / "selected_epochs.csv")
    selected = selected.set_index(["experiment", "model"]).loc[("main", "gru")]
    passed = order["auroc_ci_low"] > 0.5
    return {
        "auroc": order[["auroc", "auroc_ci_low", "auroc_ci_high"]],
        "passed": passed,
        "e_star": order.index[passed].min() if passed.any() else None,
        "dz": dz,
        "f1": f1,
        "selected": (selected["min"], selected["max"]),
    }


def symmetric_ticks(limit: float) -> list[float]:
    """Zero and one round value (0.5, 1, 2 or 5 times a power of ten) on each side."""
    scale = 10.0 ** math.floor(math.log10(limit))
    tick = max(k * scale for k in (0.5, 1, 2, 5) if k * scale <= limit)
    return [-tick, 0.0, tick]


def draw(curves: dict[str, dict], height: float) -> plt.Figure:
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(
        len(curves), 3, figsize=(WIDTH * MM, height * MM), sharex=True, squeeze=False
    )
    fig.subplots_adjust(
        left=LEFT / WIDTH,
        right=1 - RIGHT / WIDTH,
        top=1 - TOP / height,
        bottom=BOTTOM / height,
        wspace=0.34,
        hspace=0.2,
    )
    points = {
        "color": LINE,
        "lw": 1.1,
        "marker": "o",
        "ms": 2.6,
        "mew": 0.7,
        "mec": LINE,
        "clip_on": False,
        "zorder": 4,
    }
    for i, (name, c) in enumerate(curves.items()):
        for j, ax in enumerate(axes[i]):
            ax.axvspan(*c["selected"], color=BAND, lw=0, zorder=0)
            if c["e_star"] is not None:
                ax.axvline(c["e_star"], color=MUTED, lw=0.8, ls=(0, (4, 2.5)), zorder=1)
            ax.set_xscale("log")
            ax.set_xlim(0.88, 114)
            ax.xaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:g}"))
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(TITLES[j], loc="left", pad=3)
            if i == len(curves) - 1:
                ax.set_xlabel("Epoch", labelpad=1)
        a, x = c["auroc"], c["auroc"].index.to_numpy()
        ax = axes[i][0]
        ax.axhline(0.5, color=MUTED, lw=0.5, zorder=1)
        ax.errorbar(
            x,
            a["auroc"],
            yerr=[a["auroc"] - a["auroc_ci_low"], a["auroc_ci_high"] - a["auroc"]],
            fmt="none",
            ecolor=LINE,
            elinewidth=0.7,
            zorder=3,
            clip_on=False,
        )
        ax.plot(x, a["auroc"], **points, mfc="white")
        filled = {**points, "ls": "none", "zorder": 5}
        ax.plot(x[c["passed"]], a["auroc"][c["passed"]], **filled, mfc=LINE)
        ax.annotate(
            name,
            (0, 0.5),
            xycoords="axes fraction",
            xytext=(-9.6 * 72 * MM, 0),
            textcoords="offset points",
            rotation=90,
            va="center",
            ha="center",
            fontsize=7,
            fontweight="bold",
        )
        if c["e_star"] is not None:
            ax.annotate(
                "e*",
                (c["e_star"], 1),
                xycoords=("data", "axes fraction"),
                xytext=(1.5, -1),
                textcoords="offset points",
                fontsize=6.5,
                fontstyle="italic",
                va="top",
                ha="left",
            )
        axes[i][1].plot(x, c["dz"], **points, mfc=LINE)
        axes[i][2].axhline(0, color=MUTED, lw=0.5, zorder=1)
        axes[i][2].plot(x, c["f1"], **points, mfc=LINE)
    lowest = min(0.4, *(c["auroc"]["auroc_ci_low"].min() for c in curves.values()))
    dz_max = max(c["dz"].max() for c in curves.values())
    f1_max = 1.15 * max(c["f1"].abs().max() for c in curves.values())
    for left, middle, right in axes:
        left.set_ylim(max(0, lowest - 0.02), 1.02)
        left.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))
        left.yaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:.2f}"))
        middle.set_ylim(0, 1.08 * dz_max)
        middle.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
        right.set_ylim(-f1_max, f1_max)
        right.yaxis.set_major_locator(FixedLocator(symmetric_ticks(f1_max)))
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument(
        "--results", action="store_true", help="read results/ instead of runs/"
    )
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=[*DATASETS])
    parser.add_argument("--out", type=Path, default=Path("epoch_curves.pdf"))
    parser.add_argument("--height", type=float, default=35.0, help="mm")
    args = parser.parse_args()
    curves = {}
    for dataset in args.datasets:
        folder = args.runs / dataset / "analysis"
        if args.results:
            folder = ROOT / "results" / dataset
        curves[DATASETS[dataset]] = read(folder)
    figure = draw(curves, args.height)
    metadata = {"CreationDate": None} if args.out.suffix == ".pdf" else None
    figure.savefig(args.out, metadata=metadata, dpi=600)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
