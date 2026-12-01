from code.plot_utils import apply_plot_style
from itertools import combinations, product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __name__ == "__main__":
    dataset_name = "intron.30C"
    model_label = "ssVC"

    apply_plot_style()

    print("Loading epistatic coefficients...")
    epistatic_coeffs = pd.read_csv(
        f"results/{dataset_name}.{model_label}.epistatic_coeffs.csv", index_col=0
    )

    mutations = list(combinations("ACGU", 2))
    figures = {"figureS7": (2, 21), "figureS8": (5, 18)}
    xmin, xmax = -8.5, 8.5
    bins = np.linspace(xmin, xmax, 40)

    for figname, (site_i, site_j) in figures.items():
        print(f"Plotting epistatic coefficients for positions {site_i} and {site_j}...")

        fig, subplots = plt.subplots(
            len(mutations),
            len(mutations),
            figsize=(6, 6),
        )

        for (i, (a, b)), (j, (c, d)) in product(enumerate(mutations), repeat=2):
            axes = subplots[i, j]
            mutation_i = f"{a}{site_i}{b}"
            mutation_j = f"{c}{site_j}{d}"

            if i == j:
                axes.text(
                    0.5,
                    0.5,
                    f"Mutation {a}>{b}",
                    ha="center",
                    va="center",
                    fontsize=7,
                )
                axes.axis("off")

            else:
                values = epistatic_coeffs[f"{mutation_i}_{mutation_j}"].to_numpy()
                axes.hist(
                    values,
                    bins=bins,
                    color="grey",
                    alpha=1,
                )
                axes.axvline(
                    x=0, color="grey", linestyle="--", lw=0.5, alpha=0.5
                )

                label = f"{mutation_i}-{mutation_j}\n"
                label += (
                    r"$\overline{\epsilon_{UC}}(\hat f)$"
                    + f" = {np.mean(values):.2f}\n"
                )
                label += (
                    r"$\operatorname{Var}[\epsilon_{UC}](\hat f)$"
                    + f" = {np.var(values):.2f}"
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
                axes.set(
                    xlim=(xmin, xmax),
                    ylim=(0, 1000),
                    yticks=[],
                    xticklabels=[],
                )

        for axes in subplots[-1, :-1]:
            axes.set(
                xticks=[-5, 0, 5],
                xticklabels=[-5, 0, 5],
                xlabel="Epistatic coefficient\n $\\epsilon_{UC}(\\hat f)$",
            )

        for axes in subplots[1:, 0]:
            axes.set(ylabel="Density")

        fig.supylabel(
            f"Mutation at position {site_i}",
            fontsize=8,
            x=0.005,
            y=0.5,
            va="center",
        )
        fig.suptitle(
            f"Mutation at position {site_j}",
            fontsize=8,
            x=0.525,
            y=0.975,
            ha="center",
        )

        print(f"  Saving {figname}...")
        fig.subplots_adjust(
            left=0.06,
            right=0.975,
            bottom=0.09,
            top=0.95,
            wspace=0.1,
            hspace=0.1,
        )
        fig.savefig(f"figures/{figname}.png", dpi=300)
        plt.close(fig)

    print("Done.")
