from code.plot_utils import (
    FIG_WIDTH,
    POSITION_LABELS,
    add_panel_labels,
    apply_plot_style,
    get_rmsec,
    plot_cv_r2_curves,
    plot_pred_vs_obs_corr,
)

import matplotlib.pyplot as plt
import pandas as pd
from gpmap.plot.mpl import plot_correlation_U_sites, plot_interaction_matrix

if __name__ == "__main__":
    dataset_names = ["smn1", "dmsc"]
    apply_plot_style()

    print("Making figure...")
    fig, subplots = plt.subplots(
        2, 4, figsize=(1.2 * FIG_WIDTH, 0.475 * FIG_WIDTH)
    )

    for dataset_name, ax_row in zip(dataset_names, subplots):
        print(f"Loading data for {dataset_name}...")
        
        # Prior on epistatic coefficients
        ec = pd.read_csv(f"results/{dataset_name}.ler.prior_ec.csv")
        rmsec = get_rmsec(ec)

        # Empirical and estimated correltaions
        fpath = f"results/{dataset_name}.ler.corrs.csv"
        inferred_corr = pd.read_csv(fpath, dtype={"D": str}).set_index("D")
        
        # R2 curves for model comparison
        r2 = pd.read_csv(f"results/{dataset_name}.r2_curves.csv")

        #########################################################

        print("  Plotting empirical correlation landscape...")
        axes = ax_row[0]
        plot_correlation_U_sites(inferred_corr, axes, y="emp_cor")
        axes.set(ylabel="Observed correlation", xlabel="Hamming distance")

        print("  Plotting prior vs inferred correlation landscape...")
        axes = ax_row[1]
        plot_pred_vs_obs_corr(inferred_corr, axes)

        print("  Plotting prior a matrix...")
        axes = ax_row[2]
        plot_interaction_matrix(
            rmsec,
            axes,
            vmax=None,
            position_labels=POSITION_LABELS[dataset_name],
            cbar_label=r"$\sqrt{\mathbb{E}_f[\overline{\epsilon_{ij}^2}(f)]}$",
        )
        print("  Plotting R2 vs training set size for model comparison...")
        axes = ax_row[3]
        plot_cv_r2_curves(r2, axes)

    print("  Saving figure...")
    fig.tight_layout()
    fig.subplots_adjust(left=0.065, right=0.975, bottom=0.1, top=0.975)
    add_panel_labels(
        subplots, ["A", "B", "C", "D", "E", "F", "G", "H"], x_offset=-0.22
    )
    fig.savefig("figures/figure3.png", dpi=300)
    fig.savefig("figures/figure3.svg", dpi=300)
    print("Done.")
