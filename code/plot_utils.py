from code.models import pearson_r2
from itertools import combinations

import gpmap.plot.mpl as mplot
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from gpmap.plot.mpl import plot_correlation_U_sites, plot_interaction_matrix
from matplotlib import cm

######################
# Plotting constants #
######################

DATASETS = ["smn1", "dmsc", "gb1", "fyn-sh3", "intron.30C"]
DATASETS_LABELS = {
    "smn1": "SMN1 5' splice site",
    "dmsc": "Shine-Dalgarno sequence",
    "gb1": "GB1 protein",
    "fyn-sh3": "FYN-SH3 protein",
    "intron.30C": "Self-splicing intron",
}
DATASETS_ALPHABETS = {
    "smn1": "rna",
    "dmsc": "rna",
    "gb1": "protein",
    "fyn-sh3": "protein",
    "intron.30C": "rna",
}
FIG_WIDTH = 7.5
STYLE_PATH = "style.sty"
LINEPLOT_LW = 0.75
LINEPLOT_KWARGS = {
    "lw": LINEPLOT_LW,
    "err_style": "bars",
    "err_kws": {
        "capsize": LINEPLOT_LW * 0.2,
        "capthick": 0,
        "lw": LINEPLOT_LW,
        "elinewidth": 0.5,
    },
    # "errorbar": "sd",
    "ci": "sd",
}

GREYS = cm.get_cmap("binary")
BLUES = cm.get_cmap("Blues")
REDS = cm.get_cmap("Reds")
GREENS = cm.get_cmap("Greens")

MODELS_PALETTE = {
    "MEI": REDS(0.45),
    "LER": REDS(0.85),
    "LER-True": REDS(0.85),
    "VC": BLUES(0.45),
    "ssVC": BLUES(0.85),
    "ssVC-True": BLUES(0.85),
    "SitesVC": BLUES(0.85),
    "SitesVC-True": BLUES(0.85),
    "CN": GREYS(0.5),
    "Threeway": GREYS(0.6),
    "Three-way": GREYS(0.6),
    "Pairwise": GREYS(0.4),
    "Additive": GREYS(0.2),
}
MODELS_STYLES = {
    "MEI": "-",
    "CN": "-",
    "VC": "-",
    "LER": "-",
    "LER-True": "--",
    "SitesVC": "-",
    "SitesVC-True": "--",
    "ssVC": "-",
    "ssVC-True": "--",
    "Pairwise": "--",
    "Additive": "--",
    "Threeway": "--",
    "Three-way": "--",
}
POSITION_LABELS = {
    "smn1": ["-3", "-2", "-1", "+2", "+3", "+4", "+5", "+6"],
    "dmsc": np.arange(-13, -4),
    "intron": [2, 3, 4, 5, 18, 19, 20, 21],
    "intron.30C": [2, 3, 4, 5, 18, 19, 20, 21],
    "intron.37C": [2, 3, 4, 5, 18, 19, 20, 21],
    "gb1": [39, 40, 41, 54],
    "fyn-sh3": [3, 17, 19, 25, 27, 49, 54],
}

# Axis labels
RMSEC = 'RMS epistatic coefficient'
RF = 'random field'
PRIOR = 'inferred prior'
RMSEC_RF = f'{RMSEC}\n{RF}'
RMSEC_PRIOR = f'{RMSEC}\n{PRIOR}'
RMSEC_LANDSCAPE = f'{RMSEC}\ninferred landscape'

PREDICTIONS = 'Predicted fitness'
MEASURED = 'Observed fitness'
OBS_COR = 'Observed correlation'
INF_COR = 'Inferred prior correlation'

LER_INF = 'LER inferred prior'
SSVC_INF = 'ssVC inferred prior'
LER_RF = 'LER random field'
SSVC_RF = 'ssVC random field'

LER_INF_COR = f'{LER_INF} correlation'
SSVC_INF_COR = f'{SSVC_INF} correlation'
LER_RF_COR = f'{LER_RF} correlation'
SSVC_RF_COR = f'{SSVC_RF} correlation'

LER_RF_LAMBDA = f'{LER_RF} ' + r'$\lambda_U$'
SSVC_RF_LAMBDA = f'{SSVC_RF} ' + r'$\lambda_U$'
LER_INF_LAMBDA = f'{LER_INF} ' + r'$\lambda_U$'
SSVC_INF_LAMBDA = f'{SSVC_INF} ' + r'$\lambda_U$'


def apply_plot_style(overrides=None):
    """Apply project-wide matplotlib style settings.

    Parameters
    ----------
    overrides : dict or None, optional
        Additional matplotlib rcParams values to apply after loading
        :data:`STYLE_PATH`. If ``None``, only the style file is applied.

    Returns
    -------
    None
        This function updates global matplotlib style state in place.
    """
    plt.style.use(STYLE_PATH)
    if overrides:
        plt.rcParams.update(overrides)


def add_r2_label(axes, r2, fontsize=6):
    """Add an :math:`R^2` annotation to an axes.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Target axes where the text label is drawn.
    r2 : float
        Coefficient of determination to display.
    fontsize : float, optional
        Font size for the annotation text.

    Returns
    -------
    None
        The function modifies ``axes`` in place.
    """
    axes.text(
        0.05,
        0.95,
        r"$R^2$" + f"={r2:.2f}",
        transform=axes.transAxes,
        ha="left",
        va="top",
        fontsize=fontsize,
    )


def plot_pred_vs_obs_corr(corr, axes, xlabel='Prior correlation'):
    """Scatter prior versus observed correlation values.

    Parameters
    ----------
    corr : pandas.DataFrame
        DataFrame with columns ``"pred_cor"`` and ``"emp_cor"``.
    axes : matplotlib.axes.Axes
        Target axes for plotting.

    Returns
    -------
    None
        The function draws on ``axes`` and adds an :math:`R^2` label.
    """
    axes.scatter(
        corr["pred_cor"],
        corr["emp_cor"],
        color="black",
        s=5,
        alpha=0.5,
        lw=0,
    )
    r2 = pearson_r2(corr["pred_cor"], corr["emp_cor"])
    add_r2_label(axes, r2)
    axes.set(
        xlabel=xlabel,
        ylabel=OBS_COR
    )
    axes.axline(
        (0, 0), slope=1, color="grey", linestyle="--", lw=0.75, alpha=0.5
    )
    axes.axhline(0, color="grey", linestyle="--", lw=0.75, alpha=0.5)
    axes.axvline(0, color="grey", linestyle="--", lw=0.75, alpha=0.5)


def add_panel_labels(subplots, labels, x_offset=-0.1, y_offset=1.05):
    """Add panel labels to a subplot grid.

    Parameters
    ----------
    subplots : numpy.ndarray
        Array-like container of matplotlib axes (for example from
        ``plt.subplots``).
    labels : sequence of str
        Panel labels applied in traversal order of ``subplots.flat``.
    x_offset : float, optional
        Horizontal position in axes coordinates for each label.
    y_offset : float, optional
        Vertical position in axes coordinates for each label.

    Returns
    -------
    None
        Labels are added directly to each axes object.
    """
    for ax, label in zip(subplots.flat, labels):
        ax.text(
            x_offset,
            y_offset,
            label,
            transform=ax.transAxes,
            fontsize=10,
            fontweight="bold",
            va="top",
            ha="right",
        )


def plot_cv_r2_curves(r2, axes):
    """Plot cross-validation test :math:`R^2` curves by model.

    Parameters
    ----------
    r2 : pandas.DataFrame
        Long-format table containing at least ``"model"``, ``"p"``, and
        ``"r2_test"`` columns.
    axes : matplotlib.axes.Axes
        Target axes where all model curves are drawn.

    Returns
    -------
    None
        The function adds lines, axis labels, limits, and a legend to
        ``axes``.
    """
    for model, color in MODELS_PALETTE.items():
        df = r2.loc[r2["model"] == model, :].copy()
        sns.lineplot(
            x="p",
            y="r2_test",
            data=df,
            label=model,
            ax=axes,
            linestyle=MODELS_STYLES[model],
            color=color,
            **LINEPLOT_KWARGS,
        )
    axes.set(
        xlabel="Proportion of training data",
        ylabel=r"Test $R^2$",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axes.legend(loc=4, ncol=2, fontsize=6)


def plot_train_pred_comparison(
    train, axes, lims, x="f", y="y", cmap="Greys_r"
):
    """Plot training predictions versus observations as a 2D histogram.

    Parameters
    ----------
    train : pandas.DataFrame
        Table containing prediction and observation columns.
    axes : matplotlib.axes.Axes
        Target axes for the histogram and annotations.
    lims : tuple[float, float]
        Shared x/y plotting limits.
    x : str, optional
        Name of the prediction column in ``train``.
    y : str, optional
        Name of the observation column in ``train``.
    cmap : str or matplotlib.colors.Colormap, optional
        Colormap passed to :func:`seaborn.histplot`.

    Returns
    -------
    None
        The function modifies ``axes`` in place.
    """
    bins = np.linspace(lims[0], lims[-1], 100)
    x, y = train[x], train[y]
    sns.histplot(
        x=x,
        y=y,
        cmap=cmap,
        ax=axes,
        bins=(bins, bins),
        cbar=True,
        cbar_kws={
            "label": "# sequences",
            "fraction": 0.046,
            "pad": 0.04,
        },
        rasterized=True,
    )
    axes.set(
        xlim=lims,
        ylim=lims,
        xlabel="Predicted fitness",
        ylabel="Measured fitness",
    )
    axes.axline((0, 0), (1, 1), lw=0.5, c="grey", linestyle="--")
    axes.text(
        0.95,
        0.05,
        "Training data",
        transform=axes.transAxes,
        ha="right",
        va="bottom",
        fontsize=6,
    )
    r2 = pearson_r2(x, y)
    add_r2_label(axes, r2)


def plot_test_pred_comparison(test, axes, lims):
    """Plot test predictions versus observations with uncertainty intervals.

    Parameters
    ----------
    test : pandas.DataFrame
        Table containing ``"f"``, ``"f_std"``, ``"y"``, and ``"y_var"``
        columns.
    axes : matplotlib.axes.Axes
        Target axes for the scatter plot and error bars.
    lims : tuple[float, float]
        Shared x/y plotting limits.

    Returns
    -------
    None
        The function modifies ``axes`` in place.
    """
    x, xerr = test["f"], 2 * test["f_std"]
    y, yerr = test["y"], 2 * np.sqrt(test["y_var"])
    r2 = pearson_r2(y, x)

    axes.errorbar(
        x,
        y,
        xerr=xerr,
        yerr=yerr,
        color="grey",
        fmt="none",
        alpha=0.2,
        markeredgewidth=0,
        markersize=2.5,
        lw=0.5,
        zorder=1,
    )

    axes.scatter(x, y, color="black", alpha=0.5, s=2, lw=0, zorder=2)
    axes.set(
        xlim=lims,
        ylim=lims,
        xlabel="Predicted fitness",
        ylabel="Measured fitness",
    )
    axes.axline((0, 0), (1, 1), lw=0.5, c="grey", linestyle="--")
    add_r2_label(axes, r2)
    axes.text(
        0.95,
        0.05,
        "Test data",
        transform=axes.transAxes,
        ha="right",
        va="bottom",
        fontsize=6,
    )


def plot_test_pred_true_comparison(test, axes, lims):
    """Plot simulated true fitness versus predicted fitness on the test set.

    Parameters
    ----------
    test : pandas.DataFrame
        Table containing ``"f"`` (true fitness), ``"fpred"`` (predicted
        fitness), and ``"f_std"`` (predictive variance term used for
        uncertainty bars).
    axes : matplotlib.axes.Axes
        Target axes for the scatter plot and error bars.
    lims : tuple[float, float]
        Shared x/y plotting limits.

    Returns
    -------
    None
        The function modifies ``axes`` in place.
    """
    x = test["f"]
    y, yerr = test["fpred"], 2 * test["f_std"]
    r2 = pearson_r2(y, x)

    axes.errorbar(
        x,
        y,
        yerr=yerr,
        color="grey",
        fmt="none",
        alpha=0.2,
        markeredgewidth=0,
        markersize=2.5,
        lw=0.5,
        zorder=1,
    )

    axes.scatter(x, y, color="black", alpha=0.5, s=2, lw=0, zorder=2)
    axes.set(
        xlim=lims,
        ylim=lims,
        xlabel="True fitness",
        ylabel="Predicted fitness",
    )
    axes.axline((0, 0), (1, 1), lw=0.5, c="grey", linestyle="--")
    add_r2_label(axes, r2)
    axes.text(
        0.95,
        0.05,
        "Test data",
        transform=axes.transAxes,
        ha="right",
        va="bottom",
        fontsize=6,
    )


def arrange_axis(
    axes,
    x,
    y,
    ticks,
    lims,
    fontsize=8,
    xpos=0.52,
    ypos=0.52,
    ms=5,
    lw=0.75,
):
    """Format an axes for diffusion-map coordinate display.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes object to format.
    x : int or str
        Index or label for the x diffusion axis.
    y : int or str
        Index or label for the y diffusion axis.
    ticks : sequence of float
        Tick locations for both x and y axes.
    lims : tuple[float, float]
        Shared x/y axis limits.
    fontsize : float, optional
        Font size for axis-name annotations.
    xpos : float, optional
        Vertical text position (axes coordinates) for x-axis label.
    ypos : float, optional
        Horizontal text position (axes coordinates) for y-axis label.
    ms : float, optional
        Marker size used for axis arrowheads.
    lw : float, optional
        Line width for arrowheads.

    Returns
    -------
    None
        The function modifies ``axes`` in place.
    """
    axes.set(aspect="equal", xlabel="", ylabel="")
    axes.spines["left"].set(position=("data", 0), zorder=0, alpha=0.5)
    axes.spines["bottom"].set(position=("data", 0), zorder=0, alpha=0.5)
    axes.set(xticks=ticks, yticks=ticks, ylim=lims, xlim=lims)
    axes.plot(
        (1),
        (0),
        ls="",
        marker=">",
        ms=ms,
        color="black",
        transform=axes.get_yaxis_transform(),
        clip_on=False,
        lw=lw,
    )
    axes.plot(
        (0),
        (1),
        ls="",
        marker="^",
        ms=ms,
        color="black",
        transform=axes.get_xaxis_transform(),
        clip_on=False,
        lw=lw,
    )
    axes.text(
        1.02,
        xpos,
        f"Diffusion axis {x}",
        transform=axes.transAxes,
        fontsize=fontsize,
        ha="right",
        va="bottom",
    )
    axes.text(
        ypos,
        1.01,
        f"Diffusion axis {y}",
        transform=axes.transAxes,
        fontsize=fontsize,
        ha="left",
        va="top",
    )
    sns.despine(ax=axes)


def plot_landscape_histogram(axes, values, vmin, vmax, cmap="viridis"):
    """Plot a landscape histogram using the same color scale as the nodes."""
    bins = np.linspace(vmin, vmax, 30)
    mplot.plot_color_hist(axes, values, cmap=cmap, bins=bins)
    axes.set_ylabel("Frequency", fontsize=7)


def calc_hamming_distance(s1, s2):
    """Compute Hamming distance between two sequences.

    Parameters
    ----------
    s1 : sequence
        First sequence.
    s2 : sequence
        Second sequence, compared position by position with ``s1``.

    Returns
    -------
    int
        Number of positions where the sequences differ.
    """
    return np.sum([a1 != a2 for a1, a2 in zip(s1, s2)])


def calc_edges_df(seqs):
    """Create a single-mutation edge list for a sequence set.

    Parameters
    ----------
    seqs : sequence of str
        Sequence labels defining nodes in genotype space.

    Returns
    -------
    pandas.DataFrame
        DataFrame with columns ``"i"`` and ``"j"`` containing index pairs
        whose sequences differ by one mutation.
    """
    edges = []
    for i, j in combinations(range(len(seqs)), 2):
        s_i, s_j = seqs[i], seqs[j]
        if calc_hamming_distance(s_i, s_j) == 1:
            edges.append((i, j))
    edges_df = pd.DataFrame(edges, columns=["i", "j"])
    return edges_df


def plot_local_landscape(contrasts, seqs, axes, pos1="$_{2}$", pos2="$_{21}$"):
    """Plot a local genotype landscape with contrast estimates and edges.

    Parameters
    ----------
    contrasts : pandas.DataFrame
        DataFrame containing ``"estimate"`` and ``"std"`` columns aligned to
        ``seqs``.
    seqs : sequence of str
        Ordered local genotype sequences.
    axes : matplotlib.axes.Axes
        Target axes for the landscape visualization.
    pos1 : str, optional
        Subscript-style label inserted after the first character in each
        sequence annotation.
    pos2 : str, optional
        Subscript-style label inserted after the second character in each
        sequence annotation.

    Returns
    -------
    None
        The function draws error bars, connectivity edges, and node labels on
        ``axes``.
    """
    edges_df = calc_edges_df(seqs)
    nodes_df = pd.DataFrame(
        {
            "x": [calc_hamming_distance(s, seqs[0]) for s in seqs],
            "f": contrasts["estimate"].values,
            "err": 2 * contrasts["std"].values,
        },
        index=seqs,
    )

    axes.errorbar(
        nodes_df["x"],
        nodes_df["f"],
        yerr=nodes_df["err"],
        fmt="none",
        markersize=0.5,
        color="black",
        lw=0,
        ecolor="black",
        elinewidth=0.5,
        capsize=1,
        capthick=0.5,
    )

    mplot.plot_visualization(
        axes,
        nodes_df,
        x="x",
        y="f",
        edges_df=edges_df,
        nodes_color="black",
        nodes_size=0,
        edges_alpha=1,
        edges_width=0.75,
        edges_color="lightgrey",
    )
    for seq, x, y in zip(seqs, nodes_df["x"], nodes_df["f"]):
        axes.text(
            x,
            y + 0.2,
            seq[0] + pos1 + seq[1] + pos2,
            fontsize=5,
            ha="center",
        )


def get_rmsec(ec):
    """Convert pairwise RMSEC records into a symmetric matrix.

    Parameters
    ----------
    ec : pandas.DataFrame
        DataFrame with columns ``"U"`` and ``"rmsec"``, where ``"U"`` stores
        comma-separated site-index pairs (for example ``"2,5"``).

    Returns
    -------
    pandas.DataFrame
        Symmetric matrix indexed by site with RMSEC values for each pair and
        zeros on missing entries.

    Notes
    -----
    This function adds ``"i"`` and ``"j"`` columns to ``ec`` in place.
    """
    ec["i"] = [int(d.split(",")[0]) for d in ec["U"]]
    ec["j"] = [int(d.split(",")[1]) for d in ec["U"]]
    rmsec = pd.pivot_table(ec, index="i", columns="j", values="rmsec")
    sites = np.unique(ec[["i", "j"]].values)
    rmsec = rmsec.reindex(sites).fillna(0).T.reindex(sites).fillna(0)
    return rmsec + rmsec.T


def plot_prior_vs_inferred_corr(corr, inferred_corr, axes):
    """Compare inferred prior correlations against reference prior values.

    Parameters
    ----------
    corr : pandas.DataFrame
        Reference table with a ``"pred_cor"`` column.
    inferred_corr : pandas.DataFrame
        Inferred-correlation table with a ``"pred_cor"`` column aligned to
        ``corr``.
    axes : matplotlib.axes.Axes
        Target axes for the scatter plot and reference lines.

    Returns
    -------
    None
        The function modifies ``axes`` in place and annotates the plot with
        :math:`R^2`.
    """
    axes.scatter(
        inferred_corr["pred_cor"],
        corr["pred_cor"],
        color="black",
        s=3.5,
        alpha=0.5,
        lw=0,
    )
    r2 = pearson_r2(inferred_corr["pred_cor"], corr["pred_cor"])
    axes.text(
        0.05,
        0.95,
        r"$R^2$" + f"={r2:.2f}",
        transform=axes.transAxes,
        ha="left",
        va="top",
        fontsize=6,
    )
    axes.set(
        xlabel="Predicted correlation",  # yticklabels=[],
        ylabel="True prior correlation",
    )
    axes.axline(
        (0, 0), slope=1, color="grey", linestyle="--", lw=0.5, alpha=0.5
    )
    axes.axhline(0, color="grey", linestyle="--", lw=0.5, alpha=0.5)
    axes.axvline(0, color="grey", linestyle="--", lw=0.5, alpha=0.5)


def plot_obs_correlation_D(corr, axes, y, ylabel):
    plot_correlation_U_sites(corr, axes, y=y)
    axes.set(ylabel=ylabel, xlabel="Hamming distance")
    
    
def plot_rmsec(rmsec, axes, dtype, dataset_name=None, vmax=None):
    """Plot RMSEC values for inferred prior coefficients.

    Parameters
    ----------
    rmsec : pandas.DataFrame
        Symmetric matrix of RMSEC values indexed by site.
    axes : matplotlib.axes.Axes
        Target axes for the heatmap.

    Returns
    -------
    None
        The function draws a heatmap on ``axes`` and adds a colorbar.
    """
    
    if dtype == "rf":
        cbar_label = RMSEC_RF
    elif dtype == "prior":
        cbar_label = RMSEC_PRIOR
    elif dtype == "landscape":
        cbar_label = RMSEC_LANDSCAPE    
    else:
        raise ValueError(f"Invalid dtype: {dtype}. Must be 'rf', 'prior', or 'landscape'.")
    
    position_labels = POSITION_LABELS[dataset_name] if dataset_name is not None else None
    
    plot_interaction_matrix(
        rmsec,
        axes,
        vmax=vmax,
        position_labels=position_labels,
        cbar_label=cbar_label,
        scale_factor=1.
    )
