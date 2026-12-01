from code.plot_utils import (
    FIG_WIDTH,
    LER_INF_COR,
    OBS_COR,
    add_panel_labels,
    apply_plot_style,
    get_rmsec,
    plot_cv_r2_curves,
    plot_obs_correlation_D,
    plot_pred_vs_obs_corr,
    plot_rmsec,
)

import matplotlib.pyplot as plt
import pandas as pd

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

        print("  Plotting observed correlation landscape...")
        axes = ax_row[0]
        plot_obs_correlation_D(inferred_corr, axes, y="emp_cor", ylabel=OBS_COR)

        print("  Plotting prior vs inferred correlation landscape...")
        axes = ax_row[1]
        plot_pred_vs_obs_corr(inferred_corr, axes, xlabel=LER_INF_COR)

        print("  Plotting prior a matrix...")
        axes = ax_row[2]
        plot_rmsec(rmsec, axes, dtype="prior", dataset_name=dataset_name)
        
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
