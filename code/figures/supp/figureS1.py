from code.plot_utils import (
    FIG_WIDTH,
    LER_INF_LAMBDA,
    LER_RF_LAMBDA,
    SSVC_INF_LAMBDA,
    SSVC_RF_LAMBDA,
    apply_plot_style,
    pearson_r2,
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gpmap.plot.mpl import plot_correlation_U_sites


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
        r2 = pearson_r2(np.log10(x), np.log10(y))
    else:
        r2 = pearson_r2(x, y)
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



if __name__ == "__main__":
    apply_plot_style()

    print("Making figure...")
    fig, subplots = plt.subplots(
        2,
        3,
        figsize=(0.75 * FIG_WIDTH, 0.5 * FIG_WIDTH),
    )
    ylim = (5e-3, 1e4)
    xlim = (5e-3, 1e4)

    for model_label, ax_row in zip(["ler", "ssVC"], subplots):
        print(f"Loading data for simulations from {model_label}...")
        fpath = f"results/simulations.{model_label}.prior_lambda_U.csv"
        lambda_U = pd.read_csv(fpath, dtype={"U": str}).set_index("U")
        lambda_U['d_jittered'] = lambda_U['k_jittered']

        fpath = f"results/simulations.{model_label}.inferred_lambda_U.ler.csv"
        lambda_U_ler_inferred = pd.read_csv(fpath, dtype={"U": str}).set_index("U")
        lambda_U_ler_inferred['d_jittered'] = lambda_U_ler_inferred['k_jittered']

        fpath = f"results/simulations.{model_label}.inferred_lambda_U.ssVC.csv"
        lambda_U_ssVC_inferred = pd.read_csv(fpath, dtype={"U": str}).set_index("U")
        lambda_U_ssVC_inferred['d_jittered'] = lambda_U_ssVC_inferred['k_jittered']
    
        #########################################################################

        axes = ax_row[0]
        plot_correlation_U_sites(lambda_U, axes, y="lambdas")
        axes.set(
            yscale="log",
            xlabel="",
            ylim=ylim,
        )

        axes = ax_row[1]
        scatter(lambda_U_ler_inferred["lambdas"], lambda_U["lambdas"])
        axes.set(
            yscale="log",
            xscale="log",
            xlabel="",
            yticklabels=[],
            ylim=ylim,
            xlim=xlim,
        )

        axes = ax_row[2]
        scatter(lambda_U_ssVC_inferred["lambdas"], lambda_U["lambdas"])
        axes.set(
            yscale="log",
            xscale="log",
            xlabel="",
            yticklabels=[],
            ylim=ylim,
            xlim=xlim,
        )

    ###################################
    subplots[0, 0].set(ylabel=LER_RF_LAMBDA)
    subplots[1, 0].set(ylabel=SSVC_RF_LAMBDA)
    subplots[1, 0].set(xlabel='Interaction order $k$')
    subplots[1, 1].set(xlabel=LER_INF_LAMBDA)
    subplots[1, 2].set(xlabel=SSVC_INF_LAMBDA)
    for ax in subplots[0]:
        ax.set(xticklabels=[])

    print("  Saving figure...")
    fig.tight_layout()
    fig.subplots_adjust(left=0.1, right=0.98, top=0.96, bottom=0.12)
    fig.savefig("figures/figureS1.png", dpi=300)
    fig.savefig("figures/figureS1.svg", dpi=300)
    print("Done.")
