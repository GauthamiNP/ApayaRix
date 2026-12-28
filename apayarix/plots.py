"""Charts for the results folder."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

from .detectors import SUPERVISED

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"


def _style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)


def plot_comparison(results, path):
    models = sorted(results["models"].items(), key=lambda kv: kv[1]["test"]["pr_auc"])
    fig, ax = plt.subplots(figsize=(8.5, 4), layout="constrained")
    for i, (name, r) in enumerate(models):
        value, (low, high) = r["test"]["pr_auc"], r["test_pr_auc_95"]
        ax.barh(i, value, height=0.5, color=GRAY if name in SUPERVISED else BLUE)
        ax.plot([low, high], [i, i], color=INK, lw=1.2)
        ax.text(high + 0.015, i, f"{value:.2f}", va="center", color=INK)
    ax.set_yticks(range(len(models)), [n for n, _ in models], color=INK)
    ax.set_xlim(0, 1)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_xlabel("PR-AUC on the newest 20% of transactions (line: 95% range)", color=MUTED)
    ax.set_title("How well each method ranks fraud first", loc="left", color=INK, weight="bold")
    _style(ax)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_pr_curves(y, scores, path):
    fig, ax = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
    main = {"Isolation Forest": BLUE, "Local Outlier Factor": ORANGE, "Autoencoder": AQUA}
    for name, color in main.items():
        precision, recall, _ = precision_recall_curve(y, scores[name])
        # scikit-learn adds an artificial last point at recall 0, precision 1. Leave it out.
        ax.step(recall[:-1], precision[:-1], where="post", color=color, lw=2, label=name)
    ax.set(xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_xlabel("Recall: share of all fraud caught", color=MUTED)
    ax.set_ylabel("Precision: share of alerts that are fraud", color=MUTED)
    ax.set_title("Fraud caught against false alarms", loc="left", color=INK, weight="bold")
    ax.legend(frameon=False, labelcolor=INK)
    _style(ax)
    fig.savefig(path, dpi=160)
    plt.close(fig)
