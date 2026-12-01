from code.plot_utils import POSITION_LABELS, apply_plot_style
from itertools import combinations, product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __name__ == "__main__":
    dataset_name = "intron.30C"
    model_label = "ssVC"
    position_labels = POSITION_LABELS[dataset_name]
    n_positions = len(position_labels)
    apply_plot_style()

    print("Loading epistatic coefficients...")
    epistatic_coeffs = pd.read_csv(
        f"results/{dataset_name}.{model_label}.epistatic_coeffs.csv", index_col=0
    )
    print("Making figure...")
    fig, subplots = plt.subplots(n_positions, n_positions, figsize=(8, 8))

    mutations = list(combinations("ACGU", 2))

    for i, site in enumerate(position_labels):
        axes = subplots[i, i]
        axes.text(
            0.5,
            0.5 - 0.1 * (i != 0),
            f"Position {site}",
            ha="center",
            va="center",
            fontsize=8.5,
        )
        axes.axis("off")

        if i > 0:
            axes.text(
                0.5,
                0.875,
                "Squared epistatic\n coefficient $\\epsilon_{UC}(\\hat f)^2$",
                ha="center",
                va="top",
                fontsize=7,
            )
            for x, xtick in zip([0, 0.25, 0.5, 0.75, 1], [0, 5, 10, 15, 20]):
                axes.text(
                    x,
                    1.0,
                    f"{xtick}",
                    ha="center",
                    va="top",
                    fontsize=6,
                )

    squared_bins = np.linspace(0, 20, 50)
    centered_bins = np.linspace(-6, 6, 50)
    for i, j in combinations(range(n_positions), 2):
        site_i, site_j = position_labels[i], position_labels[j]
        print(f"  Plotting positions {site_i} and {site_j}...")
        columns = [
            f"{a}{site_i}{b}_{c}{site_j}{d}"
            for (a, b), (c, d) in product(mutations, repeat=2)
        ]
        coefficients = epistatic_coeffs[columns].to_numpy()
        panel_label = f"U={{{site_i}, {site_j}}}\n"

        axes = subplots[i, j]
        values = coefficients.ravel() ** 2
        mean_square = values.mean()
        axes.hist(
            values,
            bins=squared_bins,
            color="grey",
            alpha=1,
        )
        axes.axvline(
            x=mean_square,
            color="red",
            linestyle="--",
            linewidth=0.5,
        )
        label = panel_label + r"$\overline{\epsilon^2_U}(\hat f)$" + f" = {mean_square:.2f}"
        axes.text(
            0.95,
            0.95,
            label,
            transform=axes.transAxes,
            ha="right",
            va="top",
            fontsize=6,
        )
        axes.set(
            xlim=(0, 20), xticks=[0, 5, 10, 15, 20], yticks=[], xticklabels=[]
        )

        axes = subplots[j, i]
        values = (coefficients - coefficients.mean(0, keepdims=True)).ravel()
        axes.hist(
            values,
            bins=centered_bins,
            color="grey",
            alpha=1,
        )
        axes.set(
            xticks=[-5, 0, 5],
            yticks=[],
            xticklabels=[],
            xlim=(-6, 6),
            ylim=(0, 15e3),
        )
        label = panel_label + (
            r"$\overline{\operatorname{Var}}[\epsilon_U](\hat f)$"
            + f" = {np.mean(values**2):.2f}"
        )
        axes.text(
            0.95,
            0.95,
            label,
            transform=axes.transAxes,
            ha="right",
            va="top",
            fontsize=6,
        )

    for axes in subplots[-1, :-1]:
        axes.set(
            xticklabels=[-5, 0, 5],
            xlabel="Mean centered\n epistatic coefficient\n $\\epsilon_{UC}(\\hat f)-\\overline{\\epsilon_{UC}}(\\hat f)$",
        )

    for axes in subplots[1:, 0]:
        axes.set(ylabel="Density")

    print("  Saving figure...")
    fig.subplots_adjust(
        left=0.025, right=0.975, bottom=0.08, top=0.985, wspace=0.1, hspace=0.1
    )
    fname = "figureS5"
    fig.savefig(f"figures/{fname}.png", dpi=300)
    fig.savefig(f"figures/{fname}.svg", dpi=300)

    print("Done.")
