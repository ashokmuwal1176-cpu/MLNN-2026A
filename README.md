# MLNN assignment · Diabetes outcome classification

**Ashok Kumar · 25040212 · Machine Learning and Neural Networks · 2026A**

This project compares Random Forest and gradient boosting on the recorded diabetes outcome. The original workbook in `data/` contains 776 rows and eight predictors plus the outcome. Removing eight duplicate records leaves 500 negative and 268 positive observations. Keep this coursework dataset private.

## Run the experiments

Use Python 3.13. From the repository root, create an environment and run each script independently.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python chatgpt_model.py
python claude_model.py
```

On Windows, activate the environment with `.venv\Scripts\activate` in Command Prompt. On macOS the XGBoost package may require the OpenMP runtime.

## Outputs

Download the repository and open the HTML files locally in a browser.

| File | Contents |
|---|---|
| [MLNN_EDA.html](figures/MLNN_EDA.html) | Distributions, missing values and correlations |
| [Model_Results.html](figures/Model_Results.html) | Hyperparameter search and validation results |
| [MLNN_Evaluation.html](figures/MLNN_Evaluation.html) | Holdout metrics, ROC and precision–recall curves, timings and uncertainty |

The ChatGPT script recreates these three reports. It uses temporary files for row-level data and fits imputation and scaling within training folds. Both scripts use seed 42 and examine 80/20 and 70/30 splits.

The Claude script saves PNG plots in `figures/` and creates local diagnostic tables in `results/claude/`. Keep the row-level exports private. This script is adapted from an earlier Claude grid search. The later five-prompt conversation used randomised search. The earlier script's loader was checked, but training was not independently verified here. The repository does not claim to reproduce the later Claude scores.

## Interpretation

| ChatGPT model | 80/20 balanced accuracy | 70/30 balanced accuracy |
|---|---:|---:|
| Random Forest | 75.11% | 74.70% |
| Custom NumPy boosting | 72.19% | 73.37% |

The NumPy run also includes a majority baseline, logistic regression and a neural network. The boosting implementation uses second-order updates and differs from the official XGBoost package used by the Claude script. At a 0.50 threshold the forest detected 39 of 54 positives in the 80/20 test set and produced 22 false positives. Overlapping holdouts limit independent comparisons. These results do not establish clinical validity.
