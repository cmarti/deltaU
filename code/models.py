
from itertools import combinations, product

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
from scipy.special import comb
from scipy.stats import pearsonr
from tqdm import tqdm


class TruncatedBasisOperator(StackedOperator):
    def __init__(self, alphas, max_k):
        self.max_k = max_k
        self.alphas = alphas
        self.seq_length = len(alphas)
        self.positions = np.arange(self.seq_length)
        
        self.site_Ls = [alpha * np.eye(alpha) - np.ones((alpha, alpha)) for alpha in alphas]
        self.site_basis = [[np.full((alpha, 1), 1 / np.sqrt(alpha)), orth(site_L)]
                      for alpha, site_L in zip(self.alphas, self.site_Ls)]
        
        As = []
        rank = 0
        self.k_sizes = []
        for k in range(self.max_k + 1):
            k_size = 0
            for j in combinations(self.positions, k):
                matrices = [b[int(i in j)] for i, b in enumerate(self.site_basis)]
                A = KronOperator(matrices)
                As.append(A)
                rank  += A.shape[1]
                k_size += A.shape[1]
            self.k_sizes.append(k_size)
        self.rank = rank
        super().__init__(linops=As, axis=1)
    
    def transpose(self):
        As = []
        for k in range(self.max_k + 1):
            for j in combinations(self.positions, k):
                matrices = [b[int(i in j)].T for i, b in enumerate(self.site_basis)]
                A = KronOperator(matrices)
                As.append(A)
        return StackedOperator(linops=As, axis=0)


class TruncatedModel:
    def __init__(self, genotypes, max_k, lambda_k=None):
        alleles = np.array([[c for c in s] for s in genotypes])
        self.max_k = max_k
        self.alphabets = [np.unique(x) for x in alleles.T]
        self.seq_length = len(self.alphabets)
        self.alphas = [alphabet.shape[0] for alphabet in self.alphabets]
        self.genotypes = np.array([''.join(g) for g in product(*self.alphabets)])
        self.basis = TruncatedBasisOperator(alphas=self.alphas, max_k=self.max_k)
        self.genotypes_idx = {g: i for i, g in enumerate(self.genotypes)}
        self.n_params = self.basis.shape[1]
        self.beta = np.zeros(self.n_params)
        self.set_lambda(lambda_k)
    
    def set_lambda(self, lambda_k):
        if lambda_k is None:
            lambda_k = np.zeros(self.n_params)
        else:
            assert lambda_k.shape == (self.max_k + 1, ), "lambda_k must have length max_k + 1"
            lambdas = []
            for k_size, lda in zip(self.basis.k_sizes, lambda_k):
                lambdas.extend([lda] * k_size)
            lambda_k = np.array(lambdas)
            # print(lambda_k.shape, self.n_params)
        self.lambda_k = lambda_k
        self.Lambda = DiagonalOperator(lambda_k)
    
    def fit(self, X, y, y_var=None):
        idx = np.array([self.genotypes_idx[g] for g in X])
        n = self.basis.shape[0]
        S = SelIdxOperator(n, idx)
        X = S @ self.basis
        Xt = self.basis.transpose() @ S.transpose()
        
        if y_var is None or np.allclose(y_var, 0):
            A = Xt @ X #+ self.Lambda
            b = Xt @ y
        else:
            D_var_inv = DiagonalOperator(1 /y_var)
            A = Xt @ D_var_inv @ X# + self.Lambda
            b = Xt @ D_var_inv @ y
        x0 = np.zeros(self.n_params)
        self.result = minres(A, b, x0=x0)
        self.beta = self.result[0]
    
    def predict(self):
        return pd.DataFrame({'f': self.basis @ self.beta}, index=self.genotypes)
    
    def calc_loss(self, X, y, y_var=None):
        idx = np.array([self.genotypes_idx[g] for g in X])
        n = self.basis.shape[0]
        S = SelIdxOperator(n, idx)
        X = S @ self.basis
        yhat = X @ self.beta
        res = y - yhat
        if y_var is None:
            loss = np.mean(res ** 2)
        else:
            loss = np.mean(res ** 2 / y_var)
        return loss
    
    def optimize_regularization_k3(self, X, y, y_var=None):
        if self.max_k != 3:
            raise ValueError("optimize_regularization_k3 is only applicable for max_k=3")
        
        # Creating 
        lambda_grid = np.logspace(-5, 5, 20)
        u = np.random.uniform(size=len(X))
        cuts = np.percentile(u, q=[0, 20, 40, 60, 80, 100])
        
        loss = []
        for lambda_k3 in tqdm(lambda_grid):
            lambda_k3_loss = []
            for u_min, u_max in zip(cuts, cuts[1:]):
                test_idx = (u >= u_min) & (u < u_max)
                train_idx = ~test_idx
                
                train_X, train_y = X[train_idx], y[train_idx]
                test_X, test_y = X[test_idx], y[test_idx]
                if y_var is not None:
                    train_y_var, test_y_var = y_var[train_idx], y_var[test_idx]
                else:
                    train_y_var, test_y_var = None, None
                
                self.set_lambda(np.array([0, 0, 0, lambda_k3]))
                self.fit(train_X, train_y, y_var=train_y_var)
                lambda_k3_loss.append(self.calc_loss(test_X, test_y, y_var=test_y_var))
            loss.append(lambda_k3_loss)
        self.cv_loss = np.array(loss)
        self.lambda_grid = lambda_grid
        
        self.best_lambda_k3 = lambda_grid[np.argmin(np.mean(self.cv_loss, axis=1))]
        self.set_lambda(np.array([0, 0, 0, self.best_lambda_k3]))


def evaluate_predictions(y_pred, X_train, X_test, y_train, y_test, label, p):
    try:
        f_train_pred = y_pred.loc[X_train, "f"].values
        r2_train = pearsonr(f_train_pred, y_train)[0] ** 2  # type: ignore
        rmse_train = np.sqrt(np.mean((y_train - f_train_pred) ** 2))
        mae_train = np.mean(np.abs(y_train - f_train_pred))
    except KeyError:
        r2_train = np.nan
        rmse_train = np.nan
        mae_train = np.nan
    
    f_test_pred = y_pred.loc[X_test, "f"].values
    r2_test = pearsonr(f_test_pred, y_test)[0] ** 2  # type: ignore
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
    return(record)
