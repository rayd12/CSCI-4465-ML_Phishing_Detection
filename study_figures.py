import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

TEAL, ORANGE, INK, GRID = "#086D68", "#B45723", "#152E40", "#DAE3E5"
NAMES = ["Blocklist", "Logistic regression", "Linear SVM", "Boosted trees", "Trees + page counts"]


def format_axes(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, colors=INK, labelsize=10, pad=6)
    ax.grid(axis="x", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def make_figures(folder):
    plt.rcParams.update({"font.family":"DejaVu Sans", "text.color":INK,
                         "axes.labelcolor":INK, "axes.titlecolor":INK, "figure.facecolor":"white"})
    ci = pd.read_csv(folder / "intervals.csv")
    chosen = pd.read_csv(folder / "selected_models.csv").set_index("split").at["grouped", "family"]
    candidates = [("Blocklist", "domain"), ("Logistic regression", "URL"),
                  ("Linear SVM", "URL"), ("Boosted trees", "URL"), (chosen, "URL + page")]
    labels = NAMES[:4] + [("Trees" if chosen == "Boosted trees" else chosen) + " + page counts"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.35), gridspec_kw={"width_ratios":[1.35, 1]})
    for ax, metric, heading in zip(axes, ["recall", "fpr"], ["Phishing links caught", "Legitimate links flagged"]):
        format_axes(ax)
        sub = ci.query("split == 'grouped' and metric == @metric").set_index(["model", "inputs"])
        for i, key in enumerate(candidates):
            item = sub.loc[key]
            mid, lo, hi = 100 * item[["estimate", "lower", "upper"]].to_numpy(dtype=float)
            ax.plot([lo, hi], [i, i], lw=2, color=TEAL)
            ax.scatter([mid], [i], color=TEAL, s=37, zorder=3)
        ax.set_yticks(np.arange(len(candidates)), labels if metric == "recall" else [])
        ax.set_ylim(len(candidates)-.55, -.55)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}%"))
        ax.set_title(heading, fontsize=12, loc="left", fontweight="bold", pad=12)
        if metric == "recall":
            ax.set_xlim(-3,104)
            ax.set_xticks([0,25,50,75,100])
        else:
            ax.axvline(1, color=ORANGE, ls="--", lw=1.1)
            ax.set_xlim(-.055,max(1.4, 100*sub.upper.max()+.12))
    fig.subplots_adjust(left=.225, right=.97, bottom=.15, top=.86, wspace=.20)
    fig.savefig(folder / "model_comparison.png", dpi=180, facecolor="white")
    plt.close(fig)

    dif = pd.read_csv(folder / "contrasts.csv")
    dif = dif.query("comparison == 'random minus grouped' and metric == 'recall' and inputs == 'URL'").copy()
    fig, ax = plt.subplots(figsize=(8.4, 2.65))
    format_axes(ax)
    for i, (_, row) in enumerate(dif.iterrows()):
        mid, lo, hi = 100 * row[["estimate", "lower", "upper"]].to_numpy(dtype=float)
        ax.plot([lo, hi], [i, i], color=TEAL, lw=2)
        ax.scatter([mid], [i], s=46, color=TEAL, zorder=3)
    ax.axvline(0, ls="--", lw=1, color=ORANGE)
    ax.set_yticks(np.arange(len(dif)), dif.model)
    ax.set_ylim(len(dif)-.5,-.55)
    ax.set_xlabel("Random-test recall minus domain-held-out recall (percentage points)", fontsize=10, labelpad=9)
    fig.subplots_adjust(left=.23, right=.965, bottom=.29, top=.94)
    fig.savefig(folder / "split_contrasts.png", dpi=180, facecolor="white")
    plt.close(fig)
