from itertools import combinations, product
from typing import Any, cast

import numpy as np
import pandas as pd
from gpmap.linop import (
    DiagonalOperator,
    KronOperator,
    SelIdxOperator,
    StackedOperator,
)
from scipy.linalg import orth
from scipy.sparse.linalg import minres
from scipy.stats import pearsonr


class TruncatedBasisOperator(StackedOperator):
    def __init__(self, alphas, max_k):
        """Build a stacked truncated interaction basis up to order ``max_k``.

        Parameters
        ----------
        alphas : list[int]
            Number of alleles at each sequence position.
        max_k : int
            Maximum interaction order included in the basis.
        """
        self.max_k = max_k
        self.alphas = alphas
        self.seq_length = len(alphas)
        self.positions = np.arange(self.seq_length)

        self.site_Ls = [
            alpha * np.eye(alpha) - np.ones((alpha, alpha)) for alpha in alphas
        ]
        self.site_basis = [
            [np.full((alpha, 1), 1 / np.sqrt(alpha)), orth(site_L)]
            for alpha, site_L in zip(self.alphas, self.site_Ls)
        ]

        As = []
        rank = 0
        self.k_sizes = []
        for k in range(self.max_k + 1):
            k_size = 0
            for j in combinations(self.positions, k):
                matrices = [
                    b[int(i in j)] for i, b in enumerate(self.site_basis)
                ]
                A = KronOperator(matrices)
                As.append(A)
                rank += A.shape[1]
                k_size += A.shape[1]
            self.k_sizes.append(k_size)
        self.rank = rank
        super().__init__(linops=As, axis=1)

    def transpose(self):
        """Return the transpose of the truncated basis as a stacked operator."""
        As = []
        for k in range(self.max_k + 1):
            for j in combinations(self.positions, k):
                matrices = [
                    b[int(i in j)].T for i, b in enumerate(self.site_basis)
                ]
                A = KronOperator(matrices)
                As.append(A)
        return StackedOperator(linops=As, axis=0)


class TruncatedModel:
    def __init__(self, genotypes, max_k):
        """Initialize a truncated genotype-phenotype model.

        Parameters
        ----------
        genotypes : array-like[str]
            Observed genotype strings used to infer per-site alphabets.
        max_k : int
            Maximum interaction order included in the basis expansion.
        """
        alleles = np.array([[c for c in s] for s in genotypes])
        self.max_k = max_k
        self.alphabets = [np.unique(x) for x in alleles.T]
        self.seq_length = len(self.alphabets)
        self.alphas = [alphabet.shape[0] for alphabet in self.alphabets]
        self.genotypes = np.array(
            ["".join(g) for g in product(*self.alphabets)]
        )
        self.basis = TruncatedBasisOperator(
            alphas=self.alphas, max_k=self.max_k
        )
        self.genotypes_idx = {g: i for i, g in enumerate(self.genotypes)}
        self.n_params = self.basis.shape[1]
        self.beta = np.zeros(self.n_params)

    def fit(self, X, y, y_var=None):
        """Fit model coefficients via Maximum Likelihood
        by solving a linear system with MINRES.

        Parameters
        ----------
        X : array-like[str]
            Genotypes to use as design rows.
        y : np.ndarray
            Observed phenotype values aligned to ``X``.
        y_var : np.ndarray | None, optional
            Observation variances. If provided and nonzero, weighted least
            squares is used with weights ``1 / y_var``.
        """
        idx = np.array([self.genotypes_idx[g] for g in X])
        n = self.basis.shape[0]
        S = SelIdxOperator(n, idx)
        X = S @ self.basis
        Xt = self.basis.transpose() @ S.transpose()

        if y_var is None or np.all(y_var == 0):
            A = Xt @ X
            b = Xt @ y
        elif np.any(y_var == 0):
            raise ValueError("y_var cannot contain zeros. Use None for unweighted least squares.")
        else:
            D_var_inv = DiagonalOperator(1 / y_var)
            A = Xt @ D_var_inv @ X
            b = Xt @ D_var_inv @ y
        x0 = np.zeros(self.n_params)
        self.result = minres(A, b, x0=x0)
        self.beta = self.result[0]

    def predict(self):
        """Predict phenotype values for every genotype in the full genotype space."""
        return pd.DataFrame(
            {"f": self.basis @ self.beta}, index=self.genotypes
        )


def pearson_r2(x: Any, y: Any) -> float:
    """Return the squared Pearson correlation coefficient between two arrays.

    Parameters
    ----------
    x : array-like
        First set of values.
    y : array-like
        Second set of values with the same length as ``x``.

    Returns
    -------
    float
        Squared Pearson correlation coefficient, :math:`R^2`.
    """
    r_val = cast(float, pearsonr(x, y)[0])
    return r_val**2



def evaluate_predictions(y_pred, X_train, X_test, y_train, y_test, label, p):
    """Compute train/test regression metrics from predicted genotype effects.

    Parameters
    ----------
    y_pred : pd.DataFrame
        Prediction table indexed by genotype with a required ``"f"`` column.
    X_train, X_test : array-like[str]
        Genotype labels for train and test splits.
    y_train, y_test : np.ndarray
        True phenotype values for train and test splits.
    label : str
        Model label recorded in the output dictionary.
    p : int | float
        Hyperparameter or split descriptor stored in the output dictionary.

    Returns
    -------
    dict
        Summary metrics with train/test $R^2$, RMSE, MAE, and model metadata.
    """
    try:
        f_train_pred = y_pred.loc[X_train, "f"].values
        r2_train = pearson_r2(f_train_pred, y_train)
        rmse_train = np.sqrt(np.mean((y_train - f_train_pred) ** 2))
        mae_train = np.mean(np.abs(y_train - f_train_pred))
    except KeyError:
        r2_train = np.nan
        rmse_train = np.nan
        mae_train = np.nan

    f_test_pred = y_pred.loc[X_test, "f"].values
    r2_test = pearson_r2(f_test_pred, y_test)
    rmse_test = np.sqrt(np.mean((y_test - f_test_pred) ** 2))
    mae_test = np.mean(np.abs(y_test - f_test_pred))

    record = {
        "p": p,
        "r2_train": r2_train,
        "rmse_train": rmse_train,
        "mae_train": mae_train,
        "r2_test": r2_test,
        "rmse_test": rmse_test,
        "mae_test": mae_test,
        "model": label,
    }
    return record
