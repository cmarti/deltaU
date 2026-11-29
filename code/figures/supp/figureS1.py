from code.plot_utils import (
    FIG_WIDTH,
    apply_plot_style,
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gpmap.plot.mpl import plot_correlation_U_sites
from scipy.stats import pearsonr


def scatter(x, y, log_r2=True):
    axes.scatter(
        x,
        y,
        color="black",
        s=5,
        alpha=0.5,
        lw=0,
    )
    if log_r2:
        r2 = pearsonr(np.log10(x), np.log10(y))[0] ** 2
    else:
        r2 = pearsonr(x, y)[0] ** 2
    axes.text(
        0.05,
        0.95,
        r"$R^2$" + f"={r2:.2f}",
        transform=axes.transAxes,
        ha="left",
        va="top",
        fontsize=8,
    )
    axes.axline(
        (0, 0), slope=1, color="grey", linestyle="--", lw=0.75, alpha=0.5
    )


def plot_prior_vs_inferred_corr(corr, inferred_corr, axes):
    axes.scatter(
        inferred_corr["pred_cor"],
        corr["cor"],
        color="black",
        s=5,
        alpha=0.5,
        lw=0,
    )
    r2 = pearsonr(inferred_corr["pred_cor"], corr["cor"])[0] ** 2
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
        (0, 0), slope=1, color="grey", linestyle="--", lw=0.75, alpha=0.5
    )
    axes.axhline(0, color="grey", linestyle="--", lw=0.75, alpha=0.5)
    axes.axvline(0, color="grey", linestyle="--", lw=0.75, alpha=0.5)


if __name__ == "__main__":
    apply_plot_style()

    model_label = "ler"
    print(f"Loading data for simulations from {model_label}...")
    fpath = f"results/simulations.{model_label}.prior_lambda_U.csv"
    lambda_U_ler = pd.read_csv(fpath, dtype={"U": str}).set_index("U")
    lambda_U_ler['d_jittered'] = lambda_U_ler['k_jittered']

    fpath = f"results/simulations.{model_label}.inferred_lambda_U.ler.csv"
    ler_lambda_U_ler_inferred = pd.read_csv(fpath, dtype={"U": str}).set_index("U")
    ler_lambda_U_ler_inferred['d_jittered'] = ler_lambda_U_ler_inferred['k_jittered']

    fpath = f"results/simulations.{model_label}.inferred_lambda_U.ssVC.csv"
    ler_lambda_U_ssVC_inferred = pd.read_csv(fpath, dtype={"U": str}).set_index("U")
    ler_lambda_U_ssVC_inferred['d_jittered'] = ler_lambda_U_ssVC_inferred['k_jittered']
    
    model_label = "ssVC"
    print(f"Loading data for simulations from {model_label}...")
    fpath = f"results/simulations.{model_label}.prior_lambda_U.csv"
    lambda_U_ssVC = pd.read_csv(fpath, dtype={"U": str}).set_index("U")
    lambda_U_ssVC['d_jittered'] = lambda_U_ssVC['k_jittered']

    fpath = f"results/simulations.{model_label}.inferred_lambda_U.ler.csv"
    ssVC_lambda_U_ler_inferred = pd.read_csv(fpath, dtype={"U": str}).set_index("U")
    ssVC_lambda_U_ler_inferred['d_jittered'] = ssVC_lambda_U_ler_inferred['k_jittered']

    fpath = f"results/simulations.{model_label}.inferred_lambda_U.ssVC.csv"
    ssVC_lambda_U_ssVC_inferred = pd.read_csv(fpath, dtype={"U": str}).set_index("U")
    ssVC_lambda_U_ssVC_inferred['d_jittered'] = ssVC_lambda_U_ssVC_inferred['k_jittered']
    
    #########################################################################

    print("Making figure...")
    fig, subplots = plt.subplots(
        2,
        3,
        figsize=(0.75 * FIG_WIDTH, 0.5 * FIG_WIDTH),
    )
    subplots = subplots.T

    ###################################

    ylim = (5e-3, 1e4)
    xlim = (5e-3, 1e4)
    axes = subplots[0, 0]
    plot_correlation_U_sites(lambda_U_ler, axes, y="lambdas")
    axes.set(
        yscale="log",
        xlabel="",
        xticklabels=[],
        ylabel=r"LER-form random field model $\lambda_U$",
        ylim=ylim,
    )

    axes = subplots[1, 0]
    scatter(ler_lambda_U_ler_inferred["lambdas"], lambda_U_ler["lambdas"])
    axes.set(
        yscale="log",
        xscale="log",
        xlabel="",
        xticklabels=[],
        yticklabels=[],
        ylim=ylim,
        xlim=xlim,
    )

    axes = subplots[2, 0]
    scatter(ler_lambda_U_ssVC_inferred["lambdas"], lambda_U_ler["lambdas"])
    axes.set(
        yscale="log",
        xscale="log",
        xlabel="",
        xticklabels=[],
        yticklabels=[],
        ylim=ylim,
        xlim=xlim,
    )

    ###################################

    axes = subplots[0, 1]
    plot_correlation_U_sites(lambda_U_ssVC, axes, y="lambdas")
    axes.set(
        yscale="log",
        xlabel="Interaction order $k$",
        ylabel=r"ssVC-form random field model $\lambda_U$",
        ylim=ylim,
    )

    axes = subplots[1, 1]

    scatter(ssVC_lambda_U_ler_inferred["lambdas"], lambda_U_ssVC["lambdas"])
    axes.set(
        yscale="log",
        xscale="log",
        xlabel=r"LER inferred prior $\lambda_U$",
        ylim=ylim,
        yticklabels=[],
        xlim=xlim,
    )

    axes = subplots[2, 1]
    scatter(ssVC_lambda_U_ssVC_inferred["lambdas"], lambda_U_ssVC["lambdas"])
    axes.set(
        yscale="log",
        xscale="log",
        xlabel=r"ssVC inferred prior $\lambda_U$",
        ylim=ylim,
        yticklabels=[],
        xlim=xlim,
    )

    print("  Saving figure...")
    fig.tight_layout()
    fig.subplots_adjust(left=0.1, right=0.98, top=0.96, bottom=0.12)
    fig.savefig("figures/figureS1.png", dpi=300)
    fig.savefig("figures/figureS1.svg", dpi=300)
    print("Done.")
