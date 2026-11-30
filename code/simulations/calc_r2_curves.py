from code.models import TruncatedModel, evaluate_predictions

import numpy as np
import pandas as pd
from gpmap.inference import (
    ConnectednessModelRegression,
    LocalEpistasisRegression,
    MinimumEpistasisInterpolator,
    SitesVCregression,
    VCregression,
)

if __name__ == "__main__":
    # for base_model in ["ssVC"]:
    for base_model in ["ler", "ssVC"]:
        np.random.seed(0)
        print(f"Loading data fronm {base_model} model simulations...")
        data = pd.read_csv(
            f"data/processed/simulations.{base_model}.csv", index_col=0
        )
        X, y, y_var = data.index.values, data.y.values, data.y_var.values

        print("Loading true lambda_U values used for simulations...")
        lambda_U_true = pd.read_csv(
            f"results/simulations.{base_model}.prior_lambda_U.csv",
            dtype={'U': str}
        )
        print(lambda_U_true)
        true_model_label = "ssVC-True" if base_model == "ssVC" else "LER-True"

        print("Defining models to evaluate")
        kwargs = {"seq_length": 8, "alphabet_type": "rna", "cg_rtol": 1e-3}
        models = {
            "Additive": TruncatedModel(genotypes=X, max_k=1),
            "Pairwise": TruncatedModel(genotypes=X, max_k=2),
            "Threeway": TruncatedModel(genotypes=X, max_k=3),
            "MEI": MinimumEpistasisInterpolator(**kwargs),
            "VC": VCregression(**kwargs),
            "CN": ConnectednessModelRegression(**kwargs),
            "LER": LocalEpistasisRegression(**kwargs, P=2),
            "ssVC": SitesVCregression(**kwargs),
            true_model_label: SitesVCregression(
                lambdas=lambda_U_true["lambdas"].values,
                **kwargs,
            ),
        }

        print("Calculating R2 curves")
        results = []
        for p in np.geomspace(0.01, 0.99, 10):
            print(f"  Using {p * 100:.1f}% of data for training...")
            n_train = int(p * data.shape[0])
            for _ in range(3):
                u = np.random.uniform(size=data.shape[0])
                q = np.percentile(u, p * 100)
                train_idx = u <= q
                test_idx = u > q
                
                train = data.loc[train_idx, :]
                test = data.loc[test_idx, :]

                X_train = train.index.values
                f_train = train.f.values
                y_train = train.y.values
                y_var_train = train.y_var.values
                X_test, f_test = test.index.values, test.f.values

                for label, model in models.items():
                    if label == true_model_label:
                        print(f"    Loading data into {label} model...")
                        model.set_data(X=X_train, y=f_train, y_var=y_var_train)
                    else:
                        print(f"    Fitting {label} model...")
                        model.fit(X=X_train, y=y_train, y_var=y_var_train)
                    
                    print("      Predicting landsacape...")
                    pred = model.predict()

                    f_train_pred = pred.loc[X_train, "f"].values
                    f_test_pred = pred.loc[X_test, "f"].values

                    record = evaluate_predictions(
                        pred,
                        X_train,
                        X_test,
                        y_train,
                        f_test,
                        label=label,
                        p=p,
                    )
                    print(record)
                    results.append(record)

        results = pd.DataFrame(results)
        results.to_csv(f"results/simulations.{base_model}.r2.csv")
