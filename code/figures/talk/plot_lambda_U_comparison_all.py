from code.plot_utils import (
    DATASETS,
    DATASETS_LABELS,
    FIG_WIDTH,
    apply_plot_style,
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr


def compare_lambda_U(x, y, axes, log_r2=True):
    v = np.append(x["lambdas_norm"], y["lambdas_norm"])
    lims = v.min() * 0.2, v.max() * 5
    for k in x["k"].unique():
        axes.scatter(
            x.loc[x["k"] == k, "lambdas_norm"],
            y.loc[y["k"] == k, "lambdas_norm"],
            s=5,
            alpha=0.5,
            lw=0,
            label=f"$k={k}$",
        )
    if log_r2:
        r2 = pearsonr(np.log10(x["lambdas_norm"]), np.log10(y["lambdas_norm"]))[0] ** 2
    else:
        r2 = pearsonr(x["lambdas_norm"], y["lambdas_norm"])[0] ** 2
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
        (0, 0), slope=1, color="grey", linestyle="--", lw=0.5, alpha=0.5
    )
    axes.set(xlim=lims, ylim=lims)


def compare_corr_D(x, y, axes):
    for d in x["d"].unique():
        axes.scatter(
            x.loc[x["d"] == d, "pred_cor"],
            y.loc[y["d"] == d, "pred_cor"],
            s=5,
            alpha=0.5,
            lw=0,
            label=f"$d={d}$",
        )
    r2 = pearsonr(x["pred_cor"], y["pred_cor"])[0] ** 2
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
        (0, 0), slope=1, color="grey", linestyle="--", lw=0.5, alpha=0.5
    )
    axes.axvline(0, color="grey", linestyle="--", lw=0.5, alpha=0.5)
    axes.axhline(0, color="grey", linestyle="--", lw=0.5, alpha=0.5)
    axes.set(xlim=(-0.3, 1), ylim=(-0.3, 1))


if __name__ == "__main__":
    apply_plot_style()

    print("Loading data...")

    #########################################################################
    n_datasets = len(DATASETS)

    print("Making figure...")
    fig, subplots = plt.subplots(
        2,
        n_datasets,
        figsize=(1.15 * FIG_WIDTH, 0.5 * FIG_WIDTH),
    )
    subplots = subplots.T

    ###################################

    for ax_col, dataset in zip(subplots, DATASETS):
        print(f"  Loading data for {dataset} dataset...")
        lambda_U_ler = pd.read_csv(
            f"results/{dataset}.ler.lambda_U.csv",
            index_col=0,
            dtype={"U": str},
        )
        lambda_U_ssVC = pd.read_csv(
            f"results/{dataset}.ssVC.lambda_U.csv",
            index_col=0,
            dtype={"U": str},
        )
        ler_cors = pd.read_csv(
            f"results/{dataset}.ler.corrs.csv", dtype={"D": str}
        )
        ssVC_cors = pd.read_csv(
            f"results/{dataset}.ssVC.corrs.csv", dtype={"D": str}
        )

        axes = ax_col[0]
        compare_corr_D(ler_cors, ssVC_cors, axes)
        axes.set(
            xlabel=r"LER prior correlation $C_D$",
            ylabel="",
            title=DATASETS_LABELS[dataset]
        )

        axes = ax_col[1]
        compare_lambda_U(lambda_U_ler, lambda_U_ssVC, axes)
        axes.set(
            yscale="log",
            xscale="log",
            xlabel=r"LER prior $\frac{\lambda_U}{k(\emptyset)\alpha^{\ell}}$",
            ylabel="",
        )
        
    subplots[0, 0].set(ylabel=r"ssVC prior correlation $C_D$")
    subplots[0, 1].set(ylabel=r"ssVC prior $\frac{\lambda_U}{k(\emptyset)\alpha^{\ell}}$")
    subplots[0, 0].legend(
            ncol=2,
            columnspacing=0.6,
            handletextpad=0,
            fontsize=4.5,
            loc=4,
        )
    subplots[0, 1].legend(
        ncol=2,
        columnspacing=0.6,
        handletextpad=0,
        fontsize=4.5,
        loc=4,
    )

    print("  Saving figure...")
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.4, wspace=0.3)
    fig.savefig("figures/figureS10.png", dpi=300)
    fig.savefig("figures/figureS10.svg", dpi=300)
    print("Done.")
