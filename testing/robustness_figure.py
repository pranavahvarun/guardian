"""
testing/robustness_figure.py -- bar chart of the Phase 2 robustness study
(pass rate per fault), from testing/outputs/phase2/robustness_runs.csv.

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
    fig, ax = plt.subplots(figsize=(10, 4.2))
    colours = ["#1F4E79" if c == "clean" else "#5B9BD5" for c in order]
    ax.bar(range(len(p)), p.values, color=colours, width=0.7)
    for i, v in enumerate(p.values):
        ax.text(i, v + 1.5, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(p)))
    ax.set_xticklabels(order, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("scenarios as expected (%)")
    ax.set_ylim(0, 105)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Updated scenario testing: outcome under simulated band and BLE faults",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "robustness_pass.png", dpi=160)
    print(f"saved {OUT / 'robustness_pass.png'}")


if __name__ == "__main__":
    main()
