from code.plot_utils import (
    FIG_WIDTH,
    add_panel_labels,
    add_r2_label,
    apply_plot_style,
    plot_cv_r2_curves,
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gpmap.plot.mpl import plot_correlation_U_sites, plot_interaction_matrix
from scipy.stats import pearsonr


def plot_prior_vs_inferred_corr(corr, inferred_corr, axes):
    axes.scatter(
        inferred_corr["pred_cor"],
        corr["pred_cor"],
        color="black",
        s=3.5,
        alpha=0.5,
        lw=0,
    )
    r2 = pearsonr(inferred_corr["pred_cor"], corr["pred_cor"])[0] ** 2
    axes.text(
        0.05,
        0.95,
        r"$R^2$" + f"={r2:.2f}",
        transform=axes.transAxes,
        ha="left",
        va="top",
        fontsize=6,
    )
    axes.set(
        xlabel="Predicted correlation",  # yticklabels=[],
        ylabel="True prior correlation",
    )
    axes.axline(
        (0, 0), slope=1, color="grey", linestyle="--", lw=0.5, alpha=0.5
    )
    axes.axhline(0, color="grey", linestyle="--", lw=0.5, alpha=0.5)
    axes.axvline(0, color="grey", linestyle="--", lw=0.5, alpha=0.5)


def plot_test_pred_comparison(test, axes, lims):
    x = test["f"]
    y, yerr = test["fpred"], 2 * np.sqrt(test["f_std"])
    r2 = pearsonr(y, x)[0] ** 2

    axes.errorbar(
        x,
        y,
        yerr=yerr,
        color="grey",
        fmt="none",
        alpha=0.2,
        markeredgewidth=0,
        markersize=2.5,
        lw=0.5,
        zorder=1,
    )

    axes.scatter(x, y, color="black", alpha=0.5, s=2, lw=0, zorder=2)
    axes.set(
        xlim=lims,
        ylim=lims,
        xlabel="True fitness",
        ylabel="Predicted fitness",
    )
    axes.axline((0, 0), (1, 1), lw=0.5, c="grey", linestyle="--")
    add_r2_label(axes, r2)
    axes.text(
        0.95,
        0.05,
        "Test data",
        transform=axes.transAxes,
        ha="right",
        va="bottom",
        fontsize=6,
    )


if __name__ == "__main__":
    apply_plot_style()
    base_model = "ssVC"

    print("Loading data...")
    prior_corr = pd.read_csv(
        f"results/simulations.{base_model}.prior_correlations.csv",
        dtype={"D": str},
    ).set_index("D")

    inferred_corr = pd.read_csv(
        f"results/simulations.{base_model}.corrs.{base_model}.csv",
        dtype={"D": str},
    ).set_index("D")

    print("Making figure...")
    fig, subplots = plt.subplots(
        1, 2, figsize=(0.6 * FIG_WIDTH, 0.275 * FIG_WIDTH)
    )
    print("  Plotting random field model correlation...")
    axes = subplots[0]
    plot_correlation_U_sites(prior_corr, axes, y="pred_cor")
    axes.set(ylabel="ssVC random field correlation")

    print("  Plotting prior vs inferred correlation landscape...")
    axes = subplots[1]
    plot_prior_vs_inferred_corr(prior_corr, inferred_corr, axes)
    axes.set(
        ylabel="ssVC random field correlation",
        xlabel="ssVC inferred prior correlation",
    )

    print("  Saving figure...")
    fig.tight_layout()
    fig.subplots_adjust(
        left=0.125, right=0.975, top=0.95, bottom=0.2, hspace=0.35, wspace=0.45
    )
    add_panel_labels(subplots, ["A", "B"], x_offset=-0.27)
    fname = "figures/figureS1_2"
    fig.savefig(f"{fname}.png", dpi=300)
    fig.savefig(f"{fname}.svg", dpi=300)
    print("Done.")
