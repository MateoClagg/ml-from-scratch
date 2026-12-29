"""Render the held-out points using exactly the fits in compare.py."""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from compare import low_variance_signal


def render():
    y, results = low_variance_signal()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.85))
    fig.subplots_adjust(left=.07, right=.96, bottom=.2, top=.63, wspace=.2)
    fig.patch.set_facecolor("#101d30")
    fig.text(.055, .868, "Same 200 test samples. Two ways to choose one axis.",
             color="white", size=19, weight="bold")
    fig.text(.055, .78, "Synthetic data   /   Each dot is one held-out observation   /   Vertical jitter separates dots",
             color="#c0cedd", size=11)
    jitter = np.random.default_rng(3).uniform(-.22, .22, len(y))
    for ax, (name, (z, accuracy)) in zip(axes, results.items()):
        ax.set_facecolor("#101d30")
        ax.set_title(name, color="white", loc="left", size=15, weight="bold")
        ax.set_title(f"{accuracy:.1%} accuracy", color="#e7edf5", loc="right", size=13)
        for label, color in enumerate(["#58ddc4", "#ffaf67"]):
            mask = y == label
            ax.scatter(z[mask], label + jitter[mask], color=color, s=16, alpha=.84, linewidths=0)
        ax.set(ylim=(-.52, 1.52), xlim=(-3.65, 3.65))
        ax.set_yticks([0, 1], ["0", "1"])
        ax.set_xlabel("Projection in training standard deviations", color="#c0cedd", labelpad=8)
        ax.set_ylabel("Class", color="#c0cedd")
        ax.tick_params(colors="#c0cedd", length=0, pad=5)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#324158", linewidth=.75)
        ax.set_axisbelow(True)
        assert np.max(abs(z)) < 3.65
    fig.savefig(Path(__file__).with_name("projection.png"), dpi=140)


if __name__ == "__main__":
    render()
