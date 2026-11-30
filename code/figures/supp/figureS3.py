from code.plot_utils import (
    DATASETS,
    FIG_WIDTH,
    add_panel_labels,
    apply_plot_style,
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import LogLocator
from scipy.stats import pearsonr


def compare_lambda_U(x, y, axes, log_r2=True):
    v = np.append(x["lambdas_norm"], y["lambdas_norm"])
    lims = v.min() * 0.2, v.max() * 5
    axes.scatter(
        x["lambdas_norm"],
        y["lambdas_norm"],
        s=7.5,
        alpha=0.5,
        lw=0,
        color='black'
    )
    if log_r2:
        r2 = (
            pearsonr(np.log10(x["lambdas_norm"]), np.log10(y["lambdas_norm"]))[
                0
            ]
            ** 2
        )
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


def compare_corr_D(x, axes):
    axes.scatter(
        x["pred_cor"],
        x["emp_cor"],
        s=7.5,
        alpha=0.5,
        lw=0,
        color='black'
    )
    r2 = pearsonr(x["pred_cor"], x["emp_cor"])[0] ** 2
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
    axes.set(xlim=(-0.2, 1), ylim=(-0.2, 1))


if __name__ == "__main__":
    dataset = "intron.30C"
    ler_lambda_u_path = f"results/{dataset}.ler.lambda_U.csv"
    ssvc_lambda_u_path = f"results/{dataset}.ssVC.lambda_U.csv"
    ssvc_corrs_path = f"results/{dataset}.ssVC.corrs.csv"
    output_stem = "figures/figureS3"
    apply_plot_style()

    print("Loading data...")

    #########################################################################
    n_datasets = len(DATASETS)

    print("Making figure...")
    fig, subplots = plt.subplots(
        1,
        2,
        figsize=(0.65 * FIG_WIDTH, 0.35 * FIG_WIDTH),
    )

    ###################################

    lambda_u_ler = pd.read_csv(
        ler_lambda_u_path,
        index_col=0,
        dtype={"U": str},
    )
    lambda_u_ssvc = pd.read_csv(
        ssvc_lambda_u_path,
        index_col=0,
        dtype={"U": str},
    )
    ssvc_corrs = pd.read_csv(
        ssvc_corrs_path, dtype={"D": str}
    )

    axes = subplots[0]
    compare_corr_D(ssvc_corrs, axes)
    axes.set(
        xlabel=r"Observed correlation",
        ylabel=r"ssVC prior correlation",
        aspect="equal",
    )

    axes = subplots[1]
    compare_lambda_U(lambda_u_ler, lambda_u_ssvc, axes)
    axes.set(
        yscale="log",
        xscale="log",
        xlabel=r"LER prior $\frac{\lambda_U}{k(\emptyset)\alpha^{\ell}}$",
        ylabel=r"ssVC prior $\frac{\lambda_U}{k(\emptyset)\alpha^{\ell}}$",
        aspect="equal",
        xticks=np.geomspace(1e-6, 1e0, num=7),
        yticks=np.geomspace(1e-6, 1e0, num=7),
    )
    axes.xaxis.set_minor_locator(
        LogLocator(base=10, subs=np.arange(0, 10), numticks=100)
    )

    print("  Saving figure...")
    fig.tight_layout()
    add_panel_labels(
        subplots, ["A", "B"], x_offset=-0.22
    )
    # fig.subplots_adjust(hspace=0.4, wspace=0.3)
    fig.savefig(f"{output_stem}.png", dpi=300)
    fig.savefig(f"{output_stem}.svg", dpi=300)
    print("Done.")
