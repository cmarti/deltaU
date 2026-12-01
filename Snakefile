shell.prefix("source activate.sh ; source $(conda info --base)/etc/profile.d/conda.sh ; conda activate deltaU ; ")


INTRON_MFS = [0, 0.4, 0.8, 1.2, 1.6, 1.8]
SIMULATION_MODELS = ["ler", "ssVC"]
DATASET_PLOT_TABLES = ["ler.prior_ec", "ler.corrs", "r2_curves"]
PLOT_INPUTS = ["code/plot_utils.py", "code/models.py", "style.sty"]


rule plot_figure2:
    input:
        script="code/figures/main/figure2.py",
        common=PLOT_INPUTS,
        data=[
            "results/simulations.ler.prior_rmsec.csv",
            "results/simulations.ler.prior_correlations.csv",
            "results/simulations.ler.corrs.ler.csv",
            "results/simulations.ler.inferred_prior_rmsec.csv",
            "results/simulations.ler.pred.ler.csv",
            "results/simulations.ler.r2.csv",
            "results/simulations.ssVC.r2.csv",
        ],
    output:
        expand("figures/figure2.{ext}", ext=["png", "svg"]),
    shell:
        "python {input.script:q}"


rule plot_figure3:
    input:
        script="code/figures/main/figure3.py",
        common=PLOT_INPUTS,
        data=[
            expand("results/{dataset}.{table}.csv", dataset=["smn1", "dmsc"], table=DATASET_PLOT_TABLES),
        ],
    output:
        expand("figures/figure3.{ext}", ext=["png", "svg"]),
    shell:
        "python {input.script:q}"


rule plot_figure4:
    input:
        script="code/figures/main/figure4.py",
        common=PLOT_INPUTS,
        data=[
            "results/intron.30C.ler.corrs.csv",
            "results/intron.30C.ler.prior_ec.csv",
            "results/intron.30C.ssVC.landscape.csv",
            "results/intron.30C.r2_curves.csv",
            "results/intron.30C.ssVC.rmsec.csv",
            "results/intron.30C.ssVC.sites_variance_k.csv",
            "results/intron.30C.ssVC.sites_pairs_variance.csv",
        ],
    output:
        expand("figures/figure4.{ext}", ext=["png", "svg"]),
    shell:
        "python {input.script:q}"


rule plot_figure5a:
    input:
        script="code/figures/main/figure5/figure5a.py",
        common=PLOT_INPUTS,
        data=[
            "results/intron.30C.ssVC.map.mf_1.8.nodes.pq",
            "results/intron.30C.edges.npz",
        ],
    output:
        expand("figures/figure5a.{ext}", ext=["png", "svg"]),
    shell:
        "python {input.script:q}"


rule plot_figure5bch:
    input:
        script="code/figures/main/figure5/figure5bch.py",
        common=PLOT_INPUTS,
        data=[
            "results/intron.30C.ssVC.contrasts.csv",
        ],
    output:
        expand("figures/{panel}.{ext}", panel=["figure5b", "figure5c", "figure5h"], ext=["png", "svg"]),
    shell:
        "python {input.script:q}"


rule plot_figure5defg:
    input:
        script="code/figures/main/figure5/figure5defg.py",
        common=PLOT_INPUTS,
        data=[
            "results/intron.30C.ssVC.map.mf_1.6.nodes.pq",
            "results/intron.30C.edges.npz",
            "results/intron.30C.ssVC.epistatic_coeffs.csv",
        ],
    output:
        expand("figures/figure5defg.{ext}", ext=["png", "svg"]),
    shell:
        "python {input.script:q}"


rule plot_figureS1:
    input:
        script="code/figures/supp/figureS1.py",
        common=PLOT_INPUTS,
        data=[
            expand("results/simulations.{model}.prior_lambda_U.csv", model=SIMULATION_MODELS),
            expand("results/simulations.{model}.inferred_lambda_U.{fit}.csv", model=SIMULATION_MODELS, fit=SIMULATION_MODELS),
        ],
    output:
        expand("figures/figureS1.{ext}", ext=["png", "svg"]),
    shell:
        "python {input.script:q}"


rule plot_figureS2:
    input:
        script="code/figures/supp/figureS2.py",
        common=PLOT_INPUTS,
        data=[
            "results/simulations.ssVC.prior_correlations.csv",
            "results/simulations.ssVC.corrs.ssVC.csv",
        ],
    output:
        expand("figures/figureS2.{ext}", ext=["png", "svg"]),
    shell:
        "python {input.script:q}"


rule plot_figureS3:
    input:
        script="code/figures/supp/figureS3.py",
        common=PLOT_INPUTS,
        data=[
            expand("results/{dataset}.{table}.csv", dataset=["gb1", "fyn-sh3"], table=DATASET_PLOT_TABLES),
        ],
    output:
        expand("figures/figureS3.{ext}", ext=["png", "svg"]),
    shell:
        "python {input.script:q}"


rule plot_figureS4:
    input:
        script="code/figures/supp/figureS4.py",
        common=PLOT_INPUTS,
        data=[
            "results/intron.30C.ler.lambda_U.csv",
            "results/intron.30C.ssVC.lambda_U.csv",
            "results/intron.30C.ssVC.corrs.csv",
        ],
    output:
        expand("figures/figureS4.{ext}", ext=["png", "svg"]),
    shell:
        "python {input.script:q}"


rule plot_figureS5:
    input:
        script="code/figures/supp/figureS5.py",
        common=PLOT_INPUTS,
        data=[
            "results/intron.30C.ssVC.epistatic_coeffs.csv",
        ],
    output:
        expand("figures/figureS5.{ext}", ext=["png", "svg"]),
    shell:
        "python {input.script:q}"


rule plot_figureS6:
    input:
        script="code/figures/supp/figureS6.py",
        common=PLOT_INPUTS,
        data=[
            "results/intron.30C.ssVC.gamma_i_to_j.csv",
            "results/intron.30C.ssVC.gamma_i_to_jk.csv",
            "results/intron.30C.ssVC.gamma_UD_pairs.csv",
        ],
    output:
        expand("figures/figureS6.{ext}", ext=["png", "svg"]),
    shell:
        "python {input.script:q}"


rule plot_figureS7_8:
    input:
        script="code/figures/supp/figureS7_8.py",
        common=PLOT_INPUTS,
        data=[
            "results/intron.30C.ssVC.epistatic_coeffs.csv",
        ],
    output:
        expand("figures/figureS{number}.png", number=[7, 8]),
    shell:
        "python {input.script:q}"


rule plot_figureS9:
    input:
        script="code/figures/supp/figureS9.py",
        common=PLOT_INPUTS,
        data=[
            "results/intron.30C.ssVC.gamma_AiBi_to_AjBj.csv",
            "results/intron.30C.ssVC.gamma_AiBiAjBj_D.csv",
        ],
    output:
        expand("figures/figureS9.{ext}", ext=["png", "svg"]),
    shell:
        "python {input.script:q}"


rule plot_figureS10:
    input:
        script="code/figures/supp/figureS10.py",
        common=PLOT_INPUTS,
        data=[
            "results/intron.30C.ssVC.map.mf_1.6.nodes.pq",
        ],
    output:
        expand("figures/figureS10.{ext}", ext=["png", "svg"]),
    shell:
        "python {input.script:q}"


rule plot_figureS11:
    input:
        script="code/figures/supp/figureS11.py",
        common=PLOT_INPUTS,
        data=[
            "results/intron.30C.edges.npz",
            expand("results/intron.30C.ssVC.map.mf_{mf}.nodes.pq", mf=INTRON_MFS),
        ],
    output:
        expand("figures/figureS11.{ext}", ext=["png", "svg"]),
    shell:
        "python {input.script:q}"


rule figure2:
    input:
        rules.plot_figure2.output,


rule figure3:
    input:
        rules.plot_figure3.output,


rule figure4:
    input:
        rules.plot_figure4.output,


rule figure5:
    input:
        rules.plot_figure5a.output,
        rules.plot_figure5bch.output,
        rules.plot_figure5defg.output,


rule figureS1:
    input:
        rules.plot_figureS1.output,


rule figureS2:
    input:
        rules.plot_figureS2.output,


rule figureS3:
    input:
        rules.plot_figureS3.output,


rule figureS4:
    input:
        rules.plot_figureS4.output,


rule figureS5:
    input:
        rules.plot_figureS5.output,


rule figureS6:
    input:
        rules.plot_figureS6.output,


rule figureS7:
    input:
        "figures/figureS7.png",


rule figureS8:
    input:
        "figures/figureS8.png",


rule figureS9:
    input:
        rules.plot_figureS9.output,


rule figureS10:
    input:
        rules.plot_figureS10.output,


rule figureS11:
    input:
        rules.plot_figureS11.output,


rule main_figures:
    input:
        rules.figure2.input,
        rules.figure3.input,
        rules.figure4.input,
        rules.figure5.input,


rule supplementary_figures:
    input:
        rules.figureS1.input,
        rules.figureS2.input,
        rules.figureS3.input,
        rules.figureS4.input,
        rules.figureS5.input,
        rules.figureS6.input,
        rules.figureS7.input,
        rules.figureS8.input,
        rules.figureS9.input,
        rules.figureS10.input,
        rules.figureS11.input,


# Treat the checked-in analysis results as inputs unless a rebuild is requested.
RECOMPUTE = str(config.get("recompute", False)).lower() == "true"
if RECOMPUTE:
    PUBLIC_DATASETS = ["smn1", "dmsc", "gb1", "fyn-sh3"]
    CV_DATASETS = PUBLIC_DATASETS + ["intron.30C"]
    CV_DATA = ["data/processed/fyn-sh3.csv", "data/processed/intron.30C.csv"]
    CV_SPLIT_IDS = range(1, 31)
    CV_MODELS = ["MEI", "VC", "CN", "SitesVC", "LER", "Additive", "Pairwise", "Threeway"]


    rule simulate_data:
        input:
            "code/plot_utils.py",
            script="code/simulations/simulate.py",
        output:
            "results/simulations.ler.prior_a.csv",
            expand("results/simulations.{model}.{table}.csv",
                   model=SIMULATION_MODELS, table=["prior_correlations", "prior_lambda_U", "prior_rmsec"]),
            expand("data/processed/simulations.{model}.csv", model=SIMULATION_MODELS),
        shell:
            "python {input.script:q}"


    rule split_simulated_data:
        input:
            "data/processed/simulations.ler.csv",
            "data/processed/simulations.ssVC.csv",
            script="code/simulations/split_train_test.py",
        output:
            expand("data/processed/simulations.{model}.train.csv", model=SIMULATION_MODELS),
            expand("data/processed/simulations.{model}.test.csv", model=SIMULATION_MODELS),
        shell:
            "python {input.script:q}"


    rule fit_simulated_data:
        input:
            "code/plot_utils.py",
            rules.split_simulated_data.output,
            script="code/simulations/fit.py",
        output:
            expand("results/simulations.{model}.{table}.{fit}.csv",
                   model=SIMULATION_MODELS, table=["corrs", "inferred_lambda_U"], fit=SIMULATION_MODELS),
            expand("results/simulations.{model}.{table}.csv",
                   model=SIMULATION_MODELS, table=["inferred_interaction_strength", "inferred_prior_rmsec", "pred.ler"]),
        shell:
            "python {input.script:q}"


    rule calc_simulation_r2:
        input:
            "code/models.py",
            expand("data/processed/simulations.{model}.csv", model=SIMULATION_MODELS),
            expand("results/simulations.{model}.prior_lambda_U.csv", model=SIMULATION_MODELS),
            script="code/simulations/calc_r2_curves.py",
        output:
            "results/simulations.ler.r2.csv",
            "results/simulations.ssVC.r2.csv",
        shell:
            "python {input.script:q}"


    rule process_fyn_sh3:
        input:
            "data/raw/fyn-sh3.csv",
            script="code/datasets/process_fyn-sh3.py",
        output:
            "data/processed/fyn-sh3.csv",
        shell:
            "python {input.script:q}"


    rule split_datasets:
        input:
            "code/plot_utils.py",
            rules.process_fyn_sh3.output,
            script="code/datasets/split_train_test.py",
        output:
            expand("data/processed/{dataset}.{split}.csv", dataset=PUBLIC_DATASETS, split=["train", "test"]),
        shell:
            "python {input.script:q}"


    rule fit_datasets:
        input:
            "code/plot_utils.py",
            expand("data/processed/{dataset}.train.csv", dataset=PUBLIC_DATASETS),
            script="code/datasets/fit.py",
        output:
            expand("results/{dataset}.{model}.{table}.csv",
                   dataset=PUBLIC_DATASETS, model=SIMULATION_MODELS, table=["corrs", "lambda_U"]),
            expand("results/{dataset}.{model}.lambda_U.npy", dataset=PUBLIC_DATASETS, model=SIMULATION_MODELS),
            expand("results/{dataset}.ler.a.npy", dataset=PUBLIC_DATASETS),
            expand("results/{dataset}.ler.{table}.csv",
                   dataset=PUBLIC_DATASETS, table=["inferred_interaction_strength", "prior_ec"]),
        shell:
            "python {input.script:q}"


    rule process_intron_data:
        input:
            "data/raw/intron.csv",
            script="code/intron/deseq2.py",
        output:
            "data/processed/intron.30C.csv",
            "data/processed/intron.37C.csv",
        shell:
            "python {input.script:q}"


    rule split_intron_data:
        input:
            "data/processed/intron.30C.csv",
            "data/processed/intron.37C.csv",
            script="code/intron/split_train_test.py",
        output:
            "data/processed/intron.30C.train.csv",
            "data/processed/intron.30C.test.csv",
            "data/processed/intron.37C.train.csv",
            "data/processed/intron.37C.test.csv",
        shell:
            "python {input.script:q}"


    rule fit_intron:
        input:
            "data/processed/intron.30C.train.csv",
            script="code/intron/fit.py",
        output:
            "results/intron.30C.ler.a.npy",
            "results/intron.30C.ler.lambda_U.npy",
            "results/intron.30C.ssVC.lambda_U.npy",
            "results/intron.30C.interaction_strength.csv",
            "results/intron.30C.ler.corrs.csv",
            "results/intron.30C.ler.prior_ec.csv",
            "results/intron.30C.ler.lambda_U.csv",
            "results/intron.30C.ssVC.lambda_U.csv",
            "results/intron.30C.ssVC.corrs.csv",
        shell:
            "python {input.script:q}"


    rule predict_intron_landscape:
        input:
            "data/processed/intron.30C.train.csv",
            "results/intron.30C.ler.a.npy",
            "results/intron.30C.ler.lambda_U.npy",
            "results/intron.30C.ssVC.lambda_U.npy",
            script="code/intron/predict.py",
        output:
            "results/intron.30C.ler.landscape.csv",
            "results/intron.30C.ssVC.landscape.csv",
        shell:
            "python {input.script:q}"


    rule predict_intron_test:
        input:
            "data/processed/intron.30C.train.csv",
            "data/processed/intron.30C.test.csv",
            "results/intron.30C.ler.a.npy",
            "results/intron.30C.ler.lambda_U.npy",
            "results/intron.30C.ssVC.lambda_U.npy",
            script="code/intron/predict_var.py",
        output:
            "results/intron.30C.ler.pred.csv",
            "results/intron.30C.ssVC.pred.csv",
        shell:
            "python {input.script:q}"


    rule intron_contrasts:
        input:
            "data/processed/intron.30C.csv",
            "results/intron.30C.ssVC.lambda_U.npy",
            script="code/intron/calc_contrasts.py",
        output:
            "results/intron.30C.ssVC.contrasts.csv",
        shell:
            "python {input.script:q}"


    rule intron_calc_variance_components:
        input:
            "code/plot_utils.py",
            "results/intron.30C.ssVC.landscape.csv",
            script="code/intron/calc_variance_components.py",
        output:
            "results/intron.30C.ssVC.variance_k.csv",
            "results/intron.30C.ssVC.sites_variance_k.csv",
            "results/intron.30C.ssVC.sites_pairs_variance.csv",
            "results/intron.30C.ssVC.rmsec.csv",
        shell:
            "python {input.script:q}"


    rule intron_calc_visualization:
        input:
            "results/intron.30C.ssVC.landscape.csv",
            script="code/intron/calc_visualization.py",
        output:
            "results/intron.30C.edges.npz",
            expand("results/intron.30C.ssVC.map.mf_{mf}.nodes.pq", mf=INTRON_MFS),
            expand("results/intron.30C.ssVC.map.mf_{mf}.decay_rates.csv", mf=INTRON_MFS),
        shell:
            "python {input.script:q}"


    rule intron_calc_epistatic_coefficients:
        input:
            "code/plot_utils.py",
            "results/intron.30C.ssVC.landscape.csv",
            script="code/intron/calc_epistatic_coeffs.py",
        output:
            "results/intron.30C.ssVC.epistatic_coeffs.csv",
        shell:
            "python {input.script:q}"


    rule intron_calc_mut_effs:
        input:
            "code/plot_utils.py",
            "results/intron.30C.ssVC.landscape.csv",
            script="code/intron/calc_mut_effs_all.py",
        output:
            "results/intron.30C.ssVC.mut_effs.csv",
        shell:
            "python {input.script:q}"


    rule intron_calc_gamma_statistics:
        input:
            "code/plot_utils.py",
            "results/intron.30C.ssVC.landscape.csv",
            script="code/intron/calc_gamma_statistics.py",
        output:
            "results/intron.30C.ssVC.gamma_i_to_j.csv",
            "results/intron.30C.ssVC.gamma_i_to_jk.csv",
            "results/intron.30C.ssVC.gamma_UD_pairs.csv",
        shell:
            "python {input.script:q}"


    rule intron_calc_gamma_allele_statistics:
        input:
            "code/plot_utils.py",
            "results/intron.30C.ssVC.landscape.csv",
            script="code/intron/calc_gamma_allele_statistics.py",
        output:
            "results/intron.30C.ssVC.gamma_AiBi_to_AjBj.csv",
            "results/intron.30C.ssVC.gamma_AiBiAjBj_D.csv",
        shell:
            "python {input.script:q}"


    rule split_cv_data:
        input:
            "code/plot_utils.py",
            CV_DATA,
            script="code/datasets/split_cv_data.py",
        output:
            expand("data/processed/splits/{dataset}.splits.csv", dataset=CV_DATASETS),
            expand("data/processed/splits/{dataset}.{i}.{split}.csv",
                   dataset=CV_DATASETS, i=CV_SPLIT_IDS, split=["train", "test"]),
        shell:
            "mkdir -p data/processed/splits && python {input.script:q}"


    rule calc_datasets_r2_curves:
        input:
            "code/models.py",
            "code/plot_utils.py",
            CV_DATA,
            rules.split_cv_data.output,
            script="code/datasets/calc_r2_curves.py",
        output:
            expand("data/processed/splits/{dataset}.{i}.{model}.json",
                   dataset=CV_DATASETS, i=CV_SPLIT_IDS, model=CV_MODELS),
        shell:
            "python {input.script:q}"


    rule merge_datasets_r2_curves:
        input:
            "code/plot_utils.py",
            expand("data/processed/splits/{dataset}.splits.csv", dataset=CV_DATASETS),
            rules.calc_datasets_r2_curves.output,
            script="code/datasets/merge_cv_data.py",
        output:
            expand("results/{dataset}.r2_curves.csv", dataset=CV_DATASETS),
        shell:
            "python {input.script:q}"


    rule analysis:
        input:
            rules.fit_simulated_data.output,
            rules.calc_simulation_r2.output,
            rules.split_datasets.output,
            rules.fit_datasets.output,
            rules.merge_datasets_r2_curves.output,
            rules.predict_intron_landscape.output,
            rules.predict_intron_test.output,
            rules.intron_contrasts.output,
            rules.intron_calc_variance_components.output,
            rules.intron_calc_visualization.output,
            rules.intron_calc_epistatic_coefficients.output,
            rules.intron_calc_mut_effs.output,
            rules.intron_calc_gamma_statistics.output,
            rules.intron_calc_gamma_allele_statistics.output,


rule all:
    default_target: True
    input:
        rules.main_figures.input,
        rules.supplementary_figures.input,
        rules.analysis.input if RECOMPUTE else [],
