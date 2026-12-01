from code.models import pearson_r2
from code.plot_utils import (
    FIG_WIDTH,
    LER_INF,
    SSVC_INF,
    SSVC_INF_COR,
    add_panel_labels,
    add_r2_label,
    apply_plot_style,
    plot_pred_vs_obs_corr,
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import LogLocator


def plot_normalized_lambda_comparison(ler, ssvc, axes):
    """Compare normalized variance components on logarithmic axes."""
    bounds = np.concatenate((ler, ssvc))
    limits = bounds.min() * 0.2, bounds.max() * 5
    axes.scatter(ler, ssvc, s=7.5, alpha=0.5, lw=0, color="black")
    add_r2_label(axes, pearson_r2(np.log10(ler), np.log10(ssvc)), fontsize=8)
    axes.axline(
        (0, 0), slope=1, color="grey", linestyle="--", lw=0.5, alpha=0.5
    )
    normalized_lambda = r"$\frac{\lambda_U}{k(\emptyset)\alpha^{\ell}}$"
    ticks = np.geomspace(1e-6, 1, num=7)
    axes.set(
        xlim=limits,
        ylim=limits,
        xscale="log",
        yscale="log",
        xlabel=f"{LER_INF} {normalized_lambda}",
        ylabel=f"{SSVC_INF} {normalized_lambda}",
        aspect="equal",
        xticks=ticks,
        yticks=ticks,
    )
    axes.xaxis.set_minor_locator(
        LogLocator(base=10, subs=np.arange(0, 10), numticks=100)
    )


if __name__ == "__main__":
    apply_plot_style()
    dataset_name = "intron.30C"

    print("Loading data...")
    ler = pd.read_csv(
        f"results/{dataset_name}.ler.lambda_U.csv", dtype={"U": str}, index_col="U"
    )
    ssvc = pd.read_csv(
        f"results/{dataset_name}.ssVC.lambda_U.csv", dtype={"U": str}, index_col="U"
    )
    ssvc_corrs = pd.read_csv(
        f"results/{dataset_name}.ssVC.corrs.csv", dtype={"D": str}
    )

    print("Making figure...")
    fig, subplots = plt.subplots(
        1, 2, figsize=(0.65 * FIG_WIDTH, 0.35 * FIG_WIDTH)
    )

    print("  Plotting predicted vs observed correlations...")
    plot_pred_vs_obs_corr(ssvc_corrs, subplots[0], xlabel=SSVC_INF_COR)
    subplots[0].set(xlim=(-0.2, 1), ylim=(-0.2, 1), aspect="equal")

    print("  Comparing normalized variance components...")
    plot_normalized_lambda_comparison(
        ler["lambdas_norm"], ssvc.loc[ler.index, "lambdas_norm"], subplots[1]
    )

    print("  Saving figure...")
    fig.tight_layout()
    add_panel_labels(subplots, ["A", "B"], x_offset=-0.22)
    fig.savefig("figures/figureS4.png", dpi=300)
    fig.savefig("figures/figureS4.svg", dpi=300)
    print("Done.")
