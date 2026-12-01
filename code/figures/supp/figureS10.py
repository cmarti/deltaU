from code.plot_utils import (
    POSITION_LABELS,
    apply_plot_style,
    arrange_axis,
    plot_landscape_histogram,
)

import gpmap.plot.mpl as mplot
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


def style_visualization(axes, x, y):
    arrange_axis(
        axes,
        x=x,
        y=y,
        ticks=np.arange(-2, 4),
        lims=(-2, 4),
        fontsize=7,
        xpos=0.43,
        ypos=0.43,
        ms=3,
    )
    axes.set(
        xlim=(-2.25, 3.5),
        ylim=(-2.25, 3.25),
        aspect="equal",
    )
    axes.margins(0.1)


if __name__ == "__main__":
    apply_plot_style()
    dataset_name = "intron.30C"
    position_labels = POSITION_LABELS[dataset_name]
    mf = 1.6
    x, y, z = "1", "2", "3"
    print(f"Plotting visualization for {dataset_name} dataset")

    print("  Loading input data")
    nodes_df = pd.read_parquet(
        f"results/{dataset_name}.ssVC.map.mf_{mf}.nodes.pq"
    )
    nodes_df.index = [x.replace("T", "U") for x in nodes_df.index]
    allele_colors = {"A": 0.1, "C": 0.65, "G": 0.33, "U": 0.9}
    for position, site in enumerate(position_labels):
        nodes_df[site] = [allele_colors[seq[position]] for seq in nodes_df.index]

    print("  Computing background-specific allelic effects")
    seqs_array = np.array([[c for c in x] for x in nodes_df.index])
    for position, site in enumerate(position_labels):
        alleles = seqs_array.copy()
        cols = []
        for allele in "ACGU":
            alleles[:, position] = allele
            seqs = np.array(["".join(x) for x in alleles])
            label = f"{site}{allele}"
            cols.append(label)
            nodes_df[label] = nodes_df["function"].reindex(seqs).values

        means = nodes_df[cols].mean(1).values
        for col in cols:
            nodes_df[col] -= means

    print("  Plotting visualization")

    fig, subplots = plt.subplots(len(position_labels), 5, figsize=(16, 20))

    print("    Plotting nodes")
    cmap = "coolwarm"
    for site, row in zip(position_labels, subplots):
        print(f"    Coloring by alleles at position {site}...")
        axes = row[0]
        mplot.plot_nodes(
            axes,
            nodes_df,
            x=x,
            y=y,
            sort_by=z,
            sort_ascending=False,
            color=site,
            cmap="magma",
            vmin=0,
            vmax=1,
            size=1.5,
            cbar=False,
            rasterized=True,
        )
        # Add categorical legend for magma colormap
        legend_elements = [
            Patch(facecolor=plt.cm.magma(allele_colors[allele]), label=allele)
            for allele in "ACGU"
        ]
        axes.legend(handles=legend_elements, loc=4)
        style_visualization(axes, x, y)

        for allele, axes in zip("ACGU", row[1:]):
            label = f"{site}{allele}"
            print(f"      Coloring by {label}")
            legendx, legendy = -0.05, 0.25
            nodes_hist_axes = axes.inset_axes(
                (legendx, legendy - 0.125, 0.25, 0.1)
            )
            nodes_cbar_axes = axes.inset_axes(
                (legendx, legendy - 0.15, 0.25, 0.02)
            )

            vmin, vmax = -4, 4
            mplot.plot_nodes(
                axes,
                nodes_df,
                x=x,
                y=y,
                sort_by=z,
                sort_ascending=False,
                color=label,
                size=1.5,
                vmin=vmin,
                vmax=vmax,
                cmap=cmap,
                cbar_axes=nodes_cbar_axes,
                cbar_orientation="horizontal",
                rasterized=True,
            )

            plot_landscape_histogram(
                nodes_hist_axes, nodes_df[label], vmin, vmax, cmap=cmap
            )
            nodes_hist_axes.set_facecolor("none")
            nodes_cbar_axes.set(xticks=[-4, -2, 0, 2, 4])
            nodes_cbar_axes.set_xticklabels([-4, -2, 0, 2, 4], fontsize=6)
            cbar_label = f"Allelic effect\n{label}"
            nodes_cbar_axes.set_xlabel(cbar_label, fontsize=7)
            style_visualization(axes, x, y)

    print("  Saving figure...")
    fig.tight_layout()
    fig.savefig("figures/figureS10.png", dpi=300)
    fig.savefig("figures/figureS10.svg", dpi=300)
    print("Done.")
