# A Data-Driven Closed-Loop Control Approach to Drive Neural State Transitions for Mechanistic Insight

This repository contains the code and analysis notebooks used for the study "A Data-Driven Closed-Loop Control Approach to Drive Neural State Transitions for Mechanistic Insight".
It includes model training utilities, hyperparameter search helpers, and notebooks for the published analyses and figures.

## Repository layout

- `src/` contains the core training, evaluation, plotting, and control-model code.
- `analyses/` contains the notebooks and helper functions used for the reported analyses.
- `fmri_data/` contains the local data layout used by the notebooks in this repository.
- `figures/` stores generated figures and visualizations.

## Requirements

The codebase uses Python with packages including NumPy, SciPy, Matplotlib, scikit-learn, PyTorch, Optuna, Statsmodels, TensorBoard, and TensorBoardX.

## Using the code

The project is organized around notebook-based analysis and Python entry points under `src/`.
Typical entry points include:

- `src/rnn/main.py` for training the main RNN model.
- `src/control/main.py` for training the control model from a saved RNN checkpoint.
- `src/hyperparameter_search/optuna_worker.py` for Optuna-based search runs.

By default, the code now resolves data and results relative to the repository root. If your data live elsewhere, set `FMRI_CONTROL_DATA_ROOT`, `FMRI_CONTROL_RNN_RESULTS_ROOT`, `FMRI_CONTROL_SIMULATION_RESULTS_ROOT`, and `FMRI_CONTROL_CONTROL_RESULTS_ROOT` before running.

## Data and outputs

The notebooks assume an on-disk dataset layout under `fmri_data/` and external result folders for some experiments.

## Licensing

The manuscript may be shared under CC BY 4.0, but the code should normally use a software license such as MIT or Apache-2.0. This repository uses the MIT License for code.
