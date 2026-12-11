from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "tables" / "hard_6of6_coverage.csv"
OUT = HERE / "ligand_led_story_preview.png"
OUT_PDF = HERE / "ligand_led_story_preview.pdf"

FAMILIES = {
    "individual_ligand": "Individual ligand",
    "shared_ligand": "Shared ligand",
    "individual_interaction": "Individual interaction",
    "shared_protein": "Shared protein",
}

STYLES = {
    "qwen": dict(label="Qwen", color="#1677B3", marker="o", linestyle="-", linewidth=2.4),
    "loqi": dict(label="LoQI", color="#E69F00", marker="s", linestyle="-", linewidth=2.4),
    "qwen50_loqi50": dict(
        label="Qwen / LoQI 50:50",
        color="#7B3294",
        marker="D",
        linestyle="-",
        linewidth=3.1,
    ),
    "rdkit_raw": dict(
        label="RDKit raw",
        color="#6F7A83",
        marker="^",
        linestyle="--",
        linewidth=1.8,
    ),
    "rdkit_minimized": dict(
        label="RDKit minimized",
        color="#A7AFB5",
        marker="v",
        linestyle=":",
        linewidth=1.8,
    ),
}


def plot_family(ax, frame, family, *, secondary=False, letter="A"):
    subset = frame[frame["family"] == family]
    for recipe, style in STYLES.items():
        rows = subset[subset["recipe"] == recipe].sort_values("budget")
        x = rows["budget"].to_numpy()
        y = rows["coverage"].to_numpy()
        low = rows["ci_low"].to_numpy()
        high = rows["ci_high"].to_numpy()
        draw = {key: value for key, value in style.items() if key != "label"}
        ax.plot(x, y, markersize=5.3 if secondary else 6.6, **draw)
        ax.fill_between(x, low, high, color=style["color"], alpha=0.045 if secondary else 0.075, linewidth=0)

    if secondary:
        ax.set_facecolor("#F3F5F6")
    ax.set_xscale("log")
    ax.set_xlim(17, 1220)
    ax.set_ylim(18, 101)
    ax.set_xticks([20, 100, 500, 1000], ["20", "100", "500", "1,000"])
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.grid(True, color="#DCE2E6", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9 if secondary else 10)
    ax.set_title(
        f"{letter}   {FAMILIES[family]}",
        loc="left",
        fontsize=12 if secondary else 14,
        fontweight="bold",
        pad=8,
    )


def main():
    frame = pd.read_csv(DATA)
    fig = plt.figure(figsize=(15.6, 6.8), facecolor="white")
    grid = GridSpec(
        2,
        3,
        figure=fig,
        width_ratios=[1.0, 1.0, 0.66],
        height_ratios=[1, 1],
        wspace=0.22,
        hspace=0.42,
        left=0.065,
        right=0.985,
        bottom=0.13,
        top=0.69,
    )

    ax_a = fig.add_subplot(grid[:, 0])
    ax_b = fig.add_subplot(grid[:, 1], sharey=ax_a)
    ax_c = fig.add_subplot(grid[0, 2])
    ax_d = fig.add_subplot(grid[1, 2], sharex=ax_c, sharey=ax_c)

    plot_family(ax_a, frame, "individual_ligand", letter="A")
    plot_family(ax_b, frame, "shared_ligand", letter="B")
    plot_family(ax_c, frame, "individual_interaction", secondary=True, letter="C")
    plot_family(ax_d, frame, "shared_protein", secondary=True, letter="D")

    for ax in (ax_c, ax_d):
        ax.text(
            0.97,
            0.95,
            "SECONDARY VALIDATION",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.5,
            fontweight="bold",
            color="#66717A",
        )

    ax_a.set_ylabel("Expected query coverage (%)", fontsize=12)
    ax_a.set_xlabel("Conformer attempt budget per molecule", fontsize=11)
    ax_b.set_xlabel("Conformer attempt budget per molecule", fontsize=11)
    ax_b.tick_params(labelleft=False)
    ax_c.tick_params(labelbottom=False)
    ax_c.set_xticklabels([])
    ax_d.set_xlabel("Attempt budget", fontsize=9)
    ax_c.set_ylabel("Coverage (%)", fontsize=9)
    ax_d.set_ylabel("Coverage (%)", fontsize=9)

    ax_a.annotate(
        "LoQI leads Qwen at K=20",
        xy=(20, 49.65),
        xytext=(27, 68),
        color="#9A6500",
        fontsize=10,
        arrowprops=dict(arrowstyle="-", color="#C08300", linewidth=1.0),
    )
    ax_b.annotate(
        "LoQI leads Qwen at K=20",
        xy=(20, 64.52),
        xytext=(28, 82),
        color="#9A6500",
        fontsize=10,
        arrowprops=dict(arrowstyle="-", color="#C08300", linewidth=1.0),
    )
    ax_a.annotate(
        "50:50 remains at or above\nthe stronger pure mean",
        xy=(500, 82.21),
        xytext=(180, 93.5),
        color="#67267D",
        fontsize=10,
        ha="left",
        arrowprops=dict(arrowstyle="-", color="#7B3294", linewidth=1.0),
    )

    fig.suptitle(
        "Ligand-only pharmacophore recovery supports an equal-allocation default",
        fontsize=18,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.905,
        "Prespecified 6-of-6 feature requirement at 0.5 Å; shaded bands are 95% molecule-bootstrap intervals",
        ha="center",
        fontsize=12.5,
        color="#4F5B66",
    )
    handles = [
        Line2D([0], [0], markersize=6.5, **{key: value for key, value in style.items() if key != "label"})
        for style in STYLES.values()
    ]
    labels = [style["label"] for style in STYLES.values()]
    fig.legend(
        handles,
        labels,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.83),
        frameon=False,
        fontsize=10.5,
        handlelength=2.6,
        columnspacing=1.7,
    )

    fig.savefig(OUT, dpi=220, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")


if __name__ == "__main__":
    main()
