from code.plot_utils import (
    FIG_WIDTH,
    SSVC_INF_COR,
    SSVC_RF_COR,
    add_panel_labels,
    apply_plot_style,
    plot_obs_correlation_D,
    plot_prior_vs_inferred_corr,
)

import matplotlib.pyplot as plt
import pandas as pd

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
    plot_obs_correlation_D(prior_corr, axes, y='pred_cor', ylabel=SSVC_RF_COR)

    print("  Plotting prior vs inferred correlation landscape...")
    axes = subplots[1]
    plot_prior_vs_inferred_corr(prior_corr, inferred_corr, axes)
    axes.set(ylabel=SSVC_RF_COR, xlabel=SSVC_INF_COR)

    print("  Saving figure...")
    fig.tight_layout()
    fig.subplots_adjust(
        left=0.125, right=0.975, top=0.95, bottom=0.2, hspace=0.35, wspace=0.45
    )
    add_panel_labels(subplots, ["A", "B"], x_offset=-0.27)
    fname = "figures/figureS2"
    fig.savefig(f"{fname}.png", dpi=300)
    fig.savefig(f"{fname}.svg", dpi=300)
    print("Done.")
