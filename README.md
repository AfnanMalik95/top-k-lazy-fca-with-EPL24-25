# Top-k Lazy FCA

This Ordered Sets for Data Analysis project asks whether a small set of local interval rules can preserve classification quality and give an inspectable explanation. It uses English Premier League player statistics and the Wisconsin Diagnostic binary benchmark.

## Main results

The table compares voting with every eligible rule against retaining up to three rules per class. Macro F1 is averaged over ten stratified splits. Vote counts are medians of split-level medians.

| EPL inputs | All rules F1 | Top-k F1 | All rules votes | Top-k votes |
|---|---:|---:|---:|---:|
| Season totals | 0.818 | 0.784 | 48 | 6 |
| Per-90 rates | 0.826 | 0.902 | 54.75 | 5 |

On the per-90 representation, ranking by newly covered supporters raised mean macro F1 to 0.930. Random forest reached 0.957 on the same features. The full 30-feature Wisconsin representation yielded eligible rules for 40.2% of test queries. See the [report](reports/report.pdf) for the runtime, stability, abstention and worked prediction results.

## Reproduce the experiments

Use Python 3.15 and [uv](https://docs.astral.sh/uv/). Run these commands from the repository root, the directory containing this README and `pyproject.toml`.

1. Download `epl_player_stats_24_25.csv` into `data/raw/`. See the [data instructions](data/raw/README.md) for the source and checksum. Wisconsin Diagnostic comes bundled with scikit-learn.
2. Install the locked environment and register its kernel.

   ```sh
   uv sync --locked
   uv run --locked python -m ipykernel install --sys-prefix --name osda --display-name "Python (OSDA)"
   ```

3. Open [the main notebook](notebooks/Lazy_FCA_Top_K_EPL.ipynb). In your editor, select **Python (OSDA)** or choose the project's `.venv/bin/python` interpreter. If the editor shows the kernel of a parent workspace, select the interpreter inside this repository instead. Restart the kernel and run all cells.

To launch JupyterLab with the project environment, run:

```sh
uv run --with jupyterlab jupyter lab notebooks/Lazy_FCA_Top_K_EPL.ipynb
```

To run the extended study and the regression tests without opening a notebook:

```sh
uv run --locked osda
uv run --locked python -m unittest discover -s tests -v
```

The notebook writes the data audit, case figures and tables to `outputs/report_exhibits/`. The extended study writes split scores, vote counts, ranking stability, timing and abstention tables to `outputs/excellent/`.

## What is compared

- **Descriptions.** EPL uses four features for 218 defenders and forwards with at least 300 minutes, comparing totals with per-90 rates on identical split indices. Wisconsin uses all 30 measurements and an exploratory four-feature representation. Missing-value checks and class distributions are in the notebook.
- **Method.** Each query and training example define the smallest box containing both. An eligible box covers at least two same-class training examples and zero opposers. The notebook compares six ranking rules, including a score that counts only supporters added by the next box.
- **Evaluation.** Ten stratified 70/30 splits use seeds 42 and 0–8. The budgets are 1, 3, 5 and 10 per class. Shared selection uses twice the per-class budget, and random pruning uses a fixed seed. The principal metric is macro F1. The tables also report accuracy, macro precision, macro recall and split standard deviations.
- **Baselines.** Decision tree, k-nearest neighbors, logistic regression and random forest use the same features and split indices within each representation. In the repeated-split study, k-nearest neighbors and logistic regression fit their scalers to training rows only.
- **Extended checks.** Width is capped at 30% of each feature's training range. Abstention uses a margin calibrated on a validation portion of the training fold. Candidate coverage timings compare identical inputs over three paired repetitions. The repeated test sets overlap, so their standard deviations describe split-to-split variation.

## Repository layout

```text
data/raw/       EPL download instructions and local source CSV
data/processed/  Notes on feature construction
notebooks/      One main notebook
src/osda/       Data loading, interval rules, baselines and evaluation
tests/          Coverage and voting regression tests
reports/        Written report and presentation
outputs/        Generated CSVs and figures
```

The course lecture files, raw data copies, virtual environment and generated outputs are excluded from Git. The repository code uses its own package and the dependencies declared in `pyproject.toml`.

## Submission files

- [Written report](reports/report.pdf)
- [Short presentation](reports/presentation.pdf)
- [Course brief and checklist](https://github.com/Al-Toretto/lazy_fca_topk_ranking)
- [EPL dataset](https://www.kaggle.com/datasets/aesika/english-premier-league-player-stats-2425)
- [Wisconsin dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
