from code.plot_utils import (
    FIG_WIDTH,
    LER_RF_COR,
    OBS_COR,
    POSITION_LABELS,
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
from gpmap.plot.mpl import (
    plot_site_pairs_variance_components,
    plot_sites_variance_components,
)

if __name__ == "__main__":
    dataset_name = "intron.30C"
    position_labels = POSITION_LABELS[dataset_name]
    model_label = "ssVC"
    apply_plot_style()

    print(f"Plotting {model_label} model fit for {dataset_name} dataset")

    ##########################################################################

    print("Loading data for plotting")
    print("  Loading correlation data and LER estimates...")
    ler_corrs = pd.read_csv(
        f"results/{dataset_name}.ler.corrs.csv",
        dtype={"D": str},
        index_col="D",
    )

    print("  Loading a matrix from LER model...")
    ec = pd.read_csv(f"results/{dataset_name}.ler.prior_ec.csv")
    prior_rmsec = get_rmsec(ec)

    print(f"  Loading {model_label} predictions complete landscape...")
    landscape = pd.read_csv(
        f"results/{dataset_name}.{model_label}.landscape.csv", index_col=0
    )

    print("  Loading R2 values across...")
    r2 = pd.read_csv(f"results/{dataset_name}.r2_curves.csv")

    print("  Loading RMS epistatic coeffcients")
    rmsec = pd.read_csv(
        f"results/{dataset_name}.{model_label}.rmsec.csv", index_col=0
    )

    print("  Loading variance explained by interactions of order k for site i")
    fpath = f"results/{dataset_name}.{model_label}.sites_variance_k.csv"
    sites = pd.read_csv(fpath, index_col=0)

    print(
        "  Loading variance explained by interactions of order k=2 and k>2 for pairs of sites"
    )
    fpath = f"results/{dataset_name}.{model_label}.sites_pairs_variance.csv"
    m = pd.read_csv(fpath, index_col=0)

    ##########################################################################

    print("Making figure...")
    fig, subplots = plt.subplots(
        2, 4, figsize=(1.12 * FIG_WIDTH, FIG_WIDTH * 0.45)
    )

    axes = subplots[0, 0]
    axes.axis("off")

    print("  Plotting correlation landscape...")
    axes = subplots[0, 1]
    plot_obs_correlation_D(ler_corrs, axes, y="emp_cor", ylabel=OBS_COR)

    print("  Plotting predicted vs observed correlations...")
    axes = subplots[0, 2]
    plot_pred_vs_obs_corr(ler_corrs, axes, xlabel=LER_RF_COR)

    print("  Plotting a matrix...")
    axes = subplots[0, 3]
    plot_rmsec(prior_rmsec, axes, dtype='prior', dataset_name=dataset_name, vmax=4.)

    print("  Plotting R2 vs training set size for model comparison...")
    axes = subplots[1, 0]
    plot_cv_r2_curves(r2, axes)
    axes.set(ylim=(0.2, 0.8))

    print(
        "  Plotting variance explained by interactions of order k for site i"
    )
    axes = subplots[1, 1]
    plot_sites_variance_components(axes, sites)

    print("  Plotting RMS epistatic coefficients")
    axes = subplots[1, 2]
    plot_rmsec(rmsec, axes, dtype='landscape', dataset_name=dataset_name, vmax=4.)

    print(
        "  Plotting variance explained by interactions of order k=2 and k>2 for pairs of sites"
    )
    axes = subplots[1, 3]
    plot_site_pairs_variance_components(axes, m)

    print("  Saving figure...")
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.8)
    add_panel_labels(
        subplots.flatten(),
        labels=["A", "B", "C", "D", "E", "F", "G", "H"],
        x_offset=-0.32,
        y_offset=1.075,
    )
    fig.savefig("figures/figure4.png", dpi=300)
    fig.savefig("figures/figure4.svg", dpi=300)

    print("Done.")
