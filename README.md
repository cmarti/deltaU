# Inference of fitness landscapes with heterogenous patterns of epistasis across sites

This repository contains the code to reproduce the figures and analyses for in our manuscript on local epistasis regression (LER) and site-structured variance component regression (ssVC), which are implemented in [gpmap-tools](https://gpmap-tools.readthedocs.io/en/stable/).

- C. Marti-Gomez, D.M. McCandlish. *Inference of fitness landscapes with heterogenous patterns of epistasis across sites* (2025). [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.06.25.734428v1.full)

## Requirements

The analyses were performed using Python 3.8 with the following libraries:

- `gpmap-tools`
- `pydeseq2`

Additionally, this repository requires the following non-Python tools:

- [Snakemake](https://snakemake.readthedocs.io/en/stable/): A workflow management program for improved reproducibility.

## Installation

Create a Conda environment with the required dependencies as follows:

```bash
conda create -n deltaU python=3.8 
```

Activate the newly created environment and install additional Python dependencies provided in the `requirements.txt` file with the specific versions used in the original analysis:

```bash
conda activate deltaU
pip install -r requirements.txt
```

This setup should be sufficient to run the provided Python scripts in the `code` folder.

For users who wish to reproduce all or subsets of the figures automatically, we provide an additional Snakemake workflow in the `Snakefile`. To use it, create a second environment for installing Snakemake:

```bash
conda create -n snakemake bioconda::snakemake
conda activate snakemake
```

## Reproducing the Results

To generate all scripted figures from the analysis results included in the repository, run

```bash
snakemake --cores 1
```

Use a target to generate a subset of the figures.

```bash
snakemake --cores 1 main_figures
snakemake --cores 1 supplementary_figures
snakemake --cores 1 figureS11
```

The default workflow uses the checked-in tables and maps as inputs. It runs the figure scripts when their outputs are missing or out of date. Use `--dry-run` to see what is scheduled or `--forceall` to regenerate the figures from the saved results. Figure 1 is supplied as `figures/figure1.svg`. The scripts generate Figures 2–5 and S1–S11.

To explicitly rerun data processing, fitting, cross-validation, and plotting from scratch, run

```bash
snakemake --cores 1 --forceall all --config recompute=true
```

This command overwrites the saved analysis outputs. The cross-validation calculations are computationally expensive. To rebuild the analysis alone, use the `analysis` target with the same flags.

## Output

The provided scripts compute all necessary steps from the raw data in the `data` folder and populate the remaining folders in the repository:

- `data/raw`: Contains raw data files downloaded from other sources.
- `data/processed`: Contains intermediate files resulting from processing the raw data.
- `results`: Provides the results of the analyses, typically as `.csv` files.
- `figures`: Stores all panels for the different figures.
