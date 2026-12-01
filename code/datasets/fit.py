
from code.plot_utils import DATASETS

import numpy as np
import pandas as pd
from gpmap.inference import LocalEpistasisRegression, SitesVCregression

if __name__ == "__main__":
    for dataset_name in DATASETS[:-1]:
        
        print(f"Loading data for {dataset_name}...")
        data = pd.read_csv(
            f"data/processed/{dataset_name}.train.csv", index_col=0
        )
        X, y, y_var = (
            data.index.values,
            data["y"].values,
            data["y_var"].values,
        )
        seq_length = len(X[0])
        print(f"  Loaded {X.shape[0]} training sequences")
        
        ################################################
        
        print(f"Fitting SitesVC regression model to {dataset_name} data...")
        print("  Learning lambda_U values under the ssVC model")
        model_label = "ssVC"
        model = SitesVCregression(genotypes=X)
        model.fit(X, y, y_var=y_var)
    
        print("  Saving correlations under the inferred prior...")
        corrs_df = model.get_empirical_pred_correlations_df()
        corrs_df.to_csv(f"results/{dataset_name}.{model_label}.corrs.csv", index=False)
        corr1 = corrs_df["emp_cor"].values
    
        print("  Saving lambda_U")
        fpath = f"results/{dataset_name}.{model_label}.lambda_U.npy"
        np.save(fpath, model.lambdas)
        
        fpath = f"results/{dataset_name}.{model_label}.lambda_U.csv"
        lambda_U_df = model.get_variance_components()
        lambda_U_df.to_csv(fpath)
        
        ##########################################################
        
        print(f"Fitting Local Epistasis Regression model to {dataset_name} data...")
        print("  Learning interaction strenghts...")
        model_label = "ler"
        model = LocalEpistasisRegression(genotypes=X, P=2)
        model.fit(X, y, y_var=y_var)

        print("    Saving correlations under the inferred prior...")
        corrs_df = model.get_empirical_pred_correlations_df()
        corrs_df.to_csv(f"results/{dataset_name}.{model_label}.corrs.csv", index=False)
        corr2 = corrs_df["emp_cor"].values
        assert np.allclose(corr1, corr2)
        
        print("    Saving interaction strenghts a_ij")
        fpath = f"results/{dataset_name}.{model_label}.a.npy"
        np.save(fpath, model.a_values)

        print("    Saving interaction lambda_i and lambda_0")
        fpath = f"results/{dataset_name}.{model_label}.lambda_U.npy"
        np.save(fpath, model.lambda_U_lower_than_P)
        
        print("    Saving lambda_U")
        fpath = f"results/{dataset_name}.{model_label}.lambda_U.csv"
        lambda_U_df = model.get_variance_components()
        lambda_U_df.to_csv(fpath)

        print("    Saving interaction strenghts a_ij")
        position_labels = np.arange(1, model.seq_length + 1)
        a_values = model.get_a_values(position_labels=position_labels)
        a_values = pd.pivot_table(
            a_values,
            index="site1",
            columns="site2",
            values="interaction_strength",
        )
        a_values = (
            a_values.reindex(position_labels)
            .fillna(0)
            .T.reindex(position_labels)
            .fillna(0)
            .T
        )
        a_values = a_values + a_values.T
        a_values.to_csv(
            f"results/{dataset_name}.{model_label}.inferred_interaction_strength.csv"
        )
        
        print("  Saving expected statistics of local epistatic coefficients...")
        ec = model.get_Pway_epistatic_coeffs_prior_statistics(P=2)
        ec.to_csv(f"results/{dataset_name}.{model_label}.prior_ec.csv", index=False)
