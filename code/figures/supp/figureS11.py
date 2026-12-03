from code.plot_utils import (
    apply_plot_style,
    arrange_axis,
    plot_landscape_histogram,
)

import gpmap.plot.ds as dplot
import gpmap.plot.mpl as mplot
import numpy as np
import pandas as pd
from gpmap.utils import read_edges

if __name__ == "__main__":
    apply_plot_style()
    dataset_name = "intron.30C"
    model_label = "ssVC"

    x, y, z = "1", "2", "3"
    mean_functions = [0, 0.4, 0.8, 1.2, 1.6, 1.8]
    print(f"Plotting visualization for {dataset_name} dataset")

    print("  Loading edges")
    edges_df = read_edges(f"results/{dataset_name}.edges.npz")

    print("  Loading visualization coordinates under different mean functions")
    maps = {
        mf: pd.read_parquet(f"results/{dataset_name}.{model_label}.map.mf_{mf}.nodes.pq")
        for mf in mean_functions
    }
    maps[0][y] = -maps[0][y]
    maps[0.4][y] = -maps[0.4][y]

    print("  Plotting edges...")
    edge_plots = []
    for mf, nodes in maps.items():
        print(f"    Plotting edges at mean fitness {mf:.1f}...")
        edge_plots.append(
            dplot.plot_edges(nodes, edges_df=edges_df, resolution=800, x=x, y=y)
        )
    layout = edge_plots[0]
    for edge_plot in edge_plots[1:]:
        layout = layout + edge_plot
    fig = dplot.dsg_to_fig(layout.cols(3))

    print("  Plotting nodes")
    for axes, (mf, nodes_df) in zip(fig.axes, maps.items()):
        print(f"    For visualization under a mean function of {mf}")
        legendx, legendy = -0.05, 0.25
        nodes_hist_axes = axes.inset_axes((legendx, legendy - 0.125, 0.25, 0.1))
        nodes_cbar_axes = axes.inset_axes((legendx, legendy - 0.15, 0.25, 0.02))

        vmin, vmax = -5, 4
        mplot.plot_nodes(
            axes,
            nodes_df,
            x=x,
            y=y,
            sort_by=z,
            sort_ascending=False,
            size=1.5,
            vmin=vmin,
            vmax=vmax,
            cmap="viridis",
            cbar_axes=nodes_cbar_axes,
            cbar_orientation="horizontal",
            cbar_label="Fitness",
            rasterized=True,
        )
        plot_landscape_histogram(nodes_hist_axes, nodes_df["function"], vmin, vmax)
        nodes_hist_axes.set_facecolor("none")
        nodes_cbar_axes.set(xticks=[-4, -2, 0, 2, 4])
        nodes_cbar_axes.set_xticklabels([-4, -2, 0, 2, 4], fontsize=6)
        nodes_cbar_axes.set_xlabel("Fitness", fontsize=7)

        arrange_axis(
            axes,
            x=x,
            y=y,
            ticks=np.arange(-2, 4),
            lims=(-2, 4),
            fontsize=7,
            xpos=0.43,
            ypos=0.41,
        )

        axes.set(
            xlim=(-2.25, 3.5),
            ylim=(-2.25, 3.25),
            aspect="equal",
            title=f"Mean fitness = {mf:.1f}"
        )
        axes.margins(0.1)

    print("  Saving figure...")
    fig.tight_layout()
    fig.savefig("figures/figureS11.png", dpi=300)
    fig.savefig("figures/figureS11.svg", dpi=300)
    print("Done.")
