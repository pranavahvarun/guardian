"""
testing/robustness_figure.py -- chart of the Phase 2 fault study (share of
scenarios with the expected outcome under each fault), drawn from
testing/outputs/phase2/robustness_runs.csv.

    py -m testing.robustness_figure
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "testing" / "outputs" / "phase2"


def main():
    D = pd.read_csv(OUT / "robustness_runs.csv")
    order = list(dict.fromkeys(D.condition))
    p = D.groupby("condition").ok.mean().reindex(order) * 100
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    y = range(len(p))[::-1]
    colours = ["#1F4E79" if c == "clean" else "#5B9BD5" for c in order]
    ax.barh(list(y), p.values, color=colours, height=0.7)
    for yi, v in zip(y, p.values):
        ax.text(v + 1, yi, f"{v:.0f}%", va="center", fontsize=9)
    ax.set_yticks(list(y))
    ax.set_yticklabels(["no fault" if c == "clean" else c for c in order], fontsize=10)
    ax.set_xlim(0, 108)
    ax.set_xlabel("scenarios with the expected outcome (%)", fontsize=10)
    ax.tick_params(axis="x", labelsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "robustness_pass.png", dpi=200)
    print(f"saved {OUT / 'robustness_pass.png'}")


if __name__ == "__main__":
    main()
