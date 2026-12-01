import json
import os
from code.models import TruncatedModel, evaluate_predictions
from code.plot_utils import DATASETS

import pandas as pd
from gpmap.datasets import DataSet
from gpmap.inference import (
    ConnectednessModelRegression,
    LocalEpistasisRegression,
    MinimumEpistasisInterpolator,
    SitesVCregression,
    VCregression,
)


def load_dataset(dataset_name):
    if dataset_name in {"fyn-sh3", "intron.30C"}:
        data = pd.read_csv(f"data/processed/{dataset_name}.csv", index_col=0)
    else:
        data = DataSet(dataset_name).data
    return data


if __name__ == "__main__":
    for dataset_name in DATASETS:
        print(f"Evaluating dataset {dataset_name}")
        splits = pd.read_csv(
            f"data/processed/splits/{dataset_name}.splits.csv", index_col=0
        )

        data = load_dataset(dataset_name)
        genotypes = data.index.values

        for i, p in zip(splits["i"], splits["p"]):
            print(f"  Loading data for split {i} with training p={p:2f}")
            train = pd.read_csv(
                f"data/processed/splits/{dataset_name}.{i}.train.csv",
                index_col=0,
            )
            test = pd.read_csv(
                f"data/processed/splits/{dataset_name}.{i}.test.csv",
                index_col=0,
            )
            X = train.index.values
            y = train.y.values
            y_var = train.y_var.values
            X_test = test.index.values
            y_test = test.y.values

            kwargs = {"genotypes": X, "cg_rtol": 1e-3, "cg_atol": 1e-2}
            models = {
                "Additive": TruncatedModel(genotypes=X, max_k=1),
                "Pairwise": TruncatedModel(genotypes=X, max_k=2),
                "Threeway": TruncatedModel(genotypes=X, max_k=3),
                "MEI": MinimumEpistasisInterpolator(P=2, **kwargs),
                "VC": VCregression(**kwargs),
                "CN": ConnectednessModelRegression(**kwargs),
                "LER": LocalEpistasisRegression(P=2, **kwargs),
                "SitesVC": SitesVCregression(**kwargs),
            }

            for label, model in models.items():
                print(f"  {label} model")

                print("    Fitting")
                model.fit(X=X, y=y, y_var=y_var)

                print("    Predicting")
                pred = model.predict()

                print("    Evaluating")
                record = evaluate_predictions(
                    pred, X, X_test, y, y_test, label, p
                )

                print("    Saving results")
                out_dir = "data/processed/splits"
                print(record)

                os.makedirs(out_dir, exist_ok=True)
                with open(
                    os.path.join(out_dir, f"{dataset_name}.{i}.{label}.json"),
                    "w",
                ) as out:
                    json.dump(record, out, indent=2)
