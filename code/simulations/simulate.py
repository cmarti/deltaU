import numpy as np
import pandas as pd
from gpmap.inference import LocalEpistasisRegression, SitesVCregression

from code.plot_utils import get_rmsec

if __name__ == "__main__":
    np.random.seed(0)

    print("Initializing LER model")
    model_label = "ler"
    model = LocalEpistasisRegression(seq_length=8, alphabet_type="dna", P=2)
    n_Us = len(model.Us)

    # Initialize a_values to high value background interaction strength
    Us_idx = dict(zip(model.Us, np.arange(n_Us)))
    a_values = np.full(n_Us, 5e-2)

    # Add base pair stacking interactions
    pairs = [
        (0, 1),
        (0, 6),
        (0, 7),
        (1, 2),
        (1, 5),
        (1, 6),
        (1, 7),
        (2, 3),
        (2, 4),
        (2, 5),
        (2, 6),
        (3, 4),
        (3, 5),
        (4, 5),
        (5, 6),
        (6, 7),
    ]
    for pair in pairs:
        a_values[Us_idx[pair]] = 1e-4

    # Initialize lower order lambda_U
    lambda_U_lower_than_P = np.array([2e2] + [2e3] * model.seq_length)

    # Initialize model parameters
    model.set_lambda_Us(
        a_values=a_values, lambda_U_lower_than_P=lambda_U_lower_than_P
    )

    print("  Saving LER prior interaction strenghts matrix")
    position_labels = np.arange(1, model.seq_length + 1)
    a_df = model.get_a_values(position_labels=position_labels)
    a_matrix = pd.pivot_table(
        a_df, index="site1", columns="site2", values="interaction_strength"
    )
    a_matrix = (
        a_matrix.reindex(position_labels)
        .fillna(0)
        .T.reindex(position_labels)
        .fillna(0)
        .T
    )
    a_matrix = a_matrix + a_matrix.T
    a_matrix.to_csv(f"results/simulations.{model_label}.prior_a.csv")
    
    print("  Saving LER prior interaction strenghts matrix")
    position_labels = np.arange(1, model.seq_length + 1)
    ec = model.get_Pway_epistatic_coeffs_prior_statistics()
    prior_rmsec = get_rmsec(ec)
    prior_rmsec.to_csv(f"results/simulations.{model_label}.prior_rmsec.csv")

    print("  Saving LER prior correlations")
    prior_cor_df = model.get_prior_correlations_df()
    prior_cor_df.to_csv(
        f"results/simulations.{model_label}.prior_correlations.csv", index=False
    )

    print("  Saving LER lambda_U values")
    lambda_U = model.get_variance_components()
    lambda_U.to_csv(f"results/simulations.{model_label}.prior_lambda_U.csv", index=False)

    print("  Sampling f from the LER prior")
    k0 = model.aligner.predict(model.get_params())[0]
    y_var = 0.2 ** 2
    y_var_f_std_ratio = y_var / k0
    f, X, y, y_var = model.simulate(y_var=y_var)
    print(f"    Sampled fitness values with SD {np.std(f):.3f}")
    data = pd.DataFrame(
        {"f": f, "y": y, "y_var": y_var}, index=model.genotypes
    )
    data.to_csv(f"data/processed/simulations.{model_label}.csv")

    #################################################################
    np.random.seed(0)
    
    print("Initializing ssVC model")
    model_label = "ssVC"
    model = SitesVCregression(seq_length=8, alphabet_type="dna")

    print("  Setting lambda_U values for the ssVC prior")
    lambda_k = np.geomspace(1e2, 5e-2, 9)
    k = model.Us.sum(1)
    lambda_U = np.exp(np.random.normal(np.log(lambda_k)[k], scale=1.5))
    model.set_lambdas(lambda_U)

    print("  Sampling f from the ssVC prior")
    k0 = model.aligner.predict(model.lambdas)[0]
    y_var = y_var_f_std_ratio * k0
    f, X, y, y_var = model.simulate(y_var=y_var)
    print(f"    Sampled fitness values with SD {np.std(f):.3f}")
    data = pd.DataFrame(
        {"f": f, "y": y, "y_var": y_var}, index=model.genotypes
    )
    data.to_csv(f"data/processed/simulations.{model_label}.csv")

    print("  Saving ssVC prior correlations")
    prior_cor_df = model.get_prior_correlations_df()
    prior_cor_df.to_csv(
        f"results/simulations.{model_label}.prior_correlations.csv", index=False
    )

    print("  Saving ssVC prior lambda_U values")
    lambda_U = model.get_variance_components()
    lambda_U.to_csv(f"results/simulations.{model_label}.prior_lambda_U.csv", index=False)
    
    print("  Saving LER prior interaction strenghts matrix")
    position_labels = np.arange(1, model.seq_length + 1)
    ec = model.get_Pway_epistatic_coeffs_prior_statistics()
    prior_rmsec = get_rmsec(ec)
    prior_rmsec.to_csv(f"results/simulations.{model_label}.prior_rmsec.csv")

    print("Done.")
