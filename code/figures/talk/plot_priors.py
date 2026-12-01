import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns

from itertools import product
from scipy.stats import pearsonr

from gpmap.linop import ProjectionOperator
from gpmap.settings import ALPHABET
from gpmap.space import SequenceSpace
from gpmap.randwalk import WMWalk
from gpmap.plot.mpl import plot_visualization


def simulate_landscape(alpha, lambdas):
    ell = lambdas.shape[0] - 1
    P = ProjectionOperator(
        n_alleles=alpha, seq_length=ell, lambdas=np.sqrt(lambdas)
    )
    v = np.random.normal(size=alpha**ell)
    f = P @ v
    f = f / f.std()

    alphabet = ALPHABET[:alpha]
    X = np.array(["".join(seq) for seq in product(alphabet, repeat=ell)])
    return X, f


def plot_landscape(axes, X, f, use_distance, alpha=1):
    space = SequenceSpace(X=X, y=f)
    if use_distance:
        # x0 = X[np.argmax(f)]
        x0 = X[0]
        d = np.array(
            [sum([a1 != a2 for a1, a2 in zip(x0, x)]) for x in X]
        ).astype(float)
        # d += np.random.normal(scale=0.05, size=d.shape)
        nodes_df = pd.DataFrame({"x": d, "f": f}, index=X)
    else:
        nodes_df = pd.DataFrame({"x": np.arange(X.shape[0]), "f": f}, index=X)
    edges_df = space.get_edges_df()
    plot_visualization(
        axes,
        nodes_df,
        edges_df,
        x="x",
        y="f",
        nodes_color="black",
        nodes_size=30,
        nodes_alpha=alpha,
        edges_color="lightgrey",
        edges_width=1,
        edges_alpha=alpha,
    )
    axes.set(
        xlabel="Genotype",
        ylabel="Phenotype",
        # yticks=[],
        xmargin=0.15,
        ymargin=0.15,
    )

    # if use_distance:
    #     axes.set(xticks=[])
    #     sns.despine(ax=axes, bottom=True)
    # else:
    #     axes.set_xticks(np.arange(X.shape[0]), labels=X)
    #     sns.despine(ax=axes)


if __name__ == "__main__":
    # X = np.array(['AB', 'Ab', 'aB', 'ab'])
    # f = np.array([1.0, -1.0, -1.0, 1.0])

    # fig, ax = plt.subplots(figsize=(2, 2))
    # plot_landscape(ax, X, f, use_distance=False)
    # fig.tight_layout()
    # fig.savefig("figures/plot_gpmap.svg")

    X = np.array(["RS", "RG",  "SS", "SG"])
    f = np.array([1.0, 0.06, 0.125,  0.5])
    space = SequenceSpace(X=X, y=f)
    rw = WMWalk(space)
    rw.calc_visualization(mean_function=0.6)
    nodes_df = rw.nodes_df
    nodes_df['y'] = 1.
    edges_df = space.get_edges_df()

    fig, subplots = plt.subplots(1, 2, figsize=(6.5, 2.5), width_ratios=[1, 1.2], sharey=False)

    ax = subplots[0]
    plot_landscape(ax, X, f, use_distance=True)
    ax.set(
        ylabel="Minimum inhibitory\nconcentration ($\mu$g/mL)",
        xlabel="Distance from global peak",
    )
    sns.despine(ax=ax)

    ax = subplots[1]
    plot_visualization(
        ax,
        nodes_df,
        edges_df,
        x="1",
        y="y",
        nodes_cmap="viridis",
        nodes_cmap_label="Minimum inhibitory\nconcentration ($\mu$g/mL)",
        nodes_size=30,
        nodes_alpha=1,
        edges_color="lightgrey",
        edges_width=1,
        edges_alpha=1,
    )
    ax.set(
        xlabel="Diffusion axis 1",
        ylabel="",
        yticks=[],
        xmargin=0.15,
        ymargin=0.15,
    )
    sns.despine(ax=ax, left=True)

    fig.tight_layout()
    fig.subplots_adjust(wspace=0.5)
    fig.savefig("figures/plot_TEM_example.png", dpi=300)
    fig.savefig("figures/plot_TEM_example.svg")
    exit()

    # lambdas = np.array([0.0, 1.0, 0.1])
    # X, f = simulate_landscape(alpha=2, lambdas=lambdas)

    # fig, ax = plt.subplots(figsize=(3, 3))
    # plot_landscape(ax, X, f, use_distance=False)
    # fig.tight_layout()
    # plt.show()

    np.random.seed(1)
    fig, subplots = plt.subplots(
        2, 5, figsize=(10, 4), sharex=True, sharey=False
    )

    rm_yaxis = False
    for axes in subplots[0]:
        lambdas = np.array([0.0, 1.0, 0, 0, 0, 0, 0])
        X, f = simulate_landscape(alpha=2, lambdas=lambdas)
        plot_landscape(axes, X, f, use_distance=True, alpha=0.5)
        if rm_yaxis:
            sns.despine(ax=axes, bottom=True, left=True)
            axes.set(yticks=[], ylabel="")
        rm_yaxis = True
        # axes.set_title("Additive landscape")

    rm_yaxis = False
    for axes in subplots[1]:
        lambdas = np.array([0.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.01])
        X, f = simulate_landscape(alpha=2, lambdas=lambdas)
        plot_landscape(axes, X, f, use_distance=True, alpha=0.5)
        if rm_yaxis:
            sns.despine(ax=axes, bottom=True, left=True)
            axes.set(yticks=[], ylabel="")
        rm_yaxis = True
        # axes.set_title("Epistatic landscape")

    fig.tight_layout()
    fig.savefig("figures/plot_priors.png", dpi=300)
