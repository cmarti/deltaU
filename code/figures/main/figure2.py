from code.plot_utils import (
    FIG_WIDTH,
    LER_INF_COR,
    LER_RF_COR,
    OBS_COR,
    add_panel_labels,
    apply_plot_style,
    plot_cv_r2_curves,
    plot_obs_correlation_D,
    plot_prior_vs_inferred_corr,
    plot_rmsec,
    plot_test_pred_true_comparison,
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __name__ == "__main__":
    apply_plot_style()

    ############################################################
    
    print("Loading data...")
    prior_rmsec = pd.read_csv(
        "results/simulations.ler.prior_rmsec.csv", index_col=0
    )

    prior_corr = pd.read_csv(
        "results/simulations.ler.prior_correlations.csv", dtype={"D": str}
    ).set_index("D")

    inferred_corr = pd.read_csv(
        "results/simulations.ler.corrs.ler.csv", dtype={"D": str}
    ).set_index("D")
    inferred_prior_rmsec = pd.read_csv(
        "results/simulations.ler.inferred_prior_rmsec.csv", index_col=0
    )

    test = pd.read_csv(
        "results/simulations.ler.pred.ler.csv", index_col=0
    ).dropna()

    ler_r2 = pd.read_csv("results/simulations.ler.r2.csv", index_col=0)
    ssVC_r2 = pd.read_csv("results/simulations.ssVC.r2.csv", index_col=0)

    ############################################################
    
    print("Making figure...")
    fig, subplots = plt.subplots(
        2, 4, figsize=(1.2 * FIG_WIDTH, 0.475 * FIG_WIDTH)
    )

    print("  Plotting prior a matrix...")
    axes = subplots[0, 0]
    plot_rmsec(prior_rmsec, axes, dtype="rf")

    print("  Plotting random field model correlation...")
    axes = subplots[0, 1]
    plot_obs_correlation_D(prior_corr, axes, y="pred_cor", ylabel=LER_RF_COR)

    print("  Plotting observed correlation landscape...")
    axes = subplots[0, 2]
    plot_obs_correlation_D(inferred_corr, axes, y="emp_cor", ylabel=OBS_COR)

    print("  Plotting prior vs inferred correlation landscape...")
    axes = subplots[0, 3]
    plot_prior_vs_inferred_corr(prior_corr, inferred_corr, axes)
    axes.set(ylabel=LER_RF_COR, xlabel=LER_INF_COR)

    axes = subplots[1, 0]
    plot_rmsec(inferred_prior_rmsec, axes, dtype="prior")

    print("  Plotting predictions vs true in held-out sequences")
    axes = subplots[1, 1]
    plot_test_pred_true_comparison(test, axes, lims=(-8, 8))
    coverage = np.mean(
        (test["f"] > test["ci_95_lower"]) & (test["f"] < test["ci_95_upper"])
    )
    print(f"  Coverage of 95% CI: {coverage * 100:.2f}")

    print("  Plotting R2 vs training set size for LER simulations...")
    axes = subplots[1, 2]
    plot_cv_r2_curves(ler_r2, axes)

    print("  Plotting R2 vs training set size for ssVC simulations...")
    axes = subplots[1, 3]
    plot_cv_r2_curves(ssVC_r2, axes)

    print("  Saving figure...")
    fig.tight_layout()
    fig.subplots_adjust(
        left=0.05, right=0.98, top=0.98, bottom=0.125, hspace=0.35, wspace=0.75
    )
    add_panel_labels(
        subplots, ["A", "B", "C", "D", "E", "F", "G", "H"], x_offset=-0.24
    )
    
    fig.savefig("figures/figure2.png", dpi=300)
    fig.savefig("figures/figure2.svg", dpi=300)
    print("Done.")
