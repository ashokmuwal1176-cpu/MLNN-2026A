# MLNN assignment · Diabetes outcome classification

**Ashok Kumar · 25040212 · Machine Learning and Neural Networks · 2026A**

This project compares Random Forest and gradient boosting on the recorded diabetes outcome. The original workbook in `data/` contains 776 rows and eight predictors plus the outcome. Removing eight duplicate records leaves 500 negative and 268 positive observations. Keep this coursework dataset private.

## ChatGPT and Claude results

![16 ChatGPT and Claude](figures/16_ChatGPT_and_Claude.png)

The ChatGPT results were reproduced from the Excel workbook. The Claude scores were transcribed from the five-prompt conversation and have not been independently reproduced. The supplied Claude script comes from an earlier grid search, so running it will not recreate the later randomised search.

| Workflow | Split | Model | Test ROC-AUC | Recall | F1 |
|---|---|---|---:|---:|---:|
| ChatGPT | 80/20 | Logistic | 0.839 | 0.574 | 0.667 |
| ChatGPT | 80/20 | Random Forest | 0.844 | 0.722 | 0.678 |
| ChatGPT | 80/20 | Custom boosting | 0.833 | 0.704 | 0.644 |
| ChatGPT | 70/30 | Logistic | 0.823 | 0.556 | 0.621 |
| ChatGPT | 70/30 | Random Forest | 0.819 | 0.741 | 0.674 |
| ChatGPT | 70/30 | Custom boosting | 0.806 | 0.741 | 0.659 |
| Claude | 80/20 | Logistic | 0.796 | 0.722 | 0.650 |
| Claude | 80/20 | Random Forest | 0.804 | 0.778 | 0.672 |
| Claude | 80/20 | XGBoost | 0.811 | 0.741 | 0.640 |
| Claude | 70/30 | Logistic | 0.824 | 0.704 | 0.675 |
| Claude | 70/30 | Random Forest | 0.826 | 0.741 | 0.674 |
| Claude | 70/30 | XGBoost | 0.829 | 0.704 | 0.648 |

Random Forest led the ChatGPT run on balanced accuracy at 75.11% and 74.70%. In Claude’s results, XGBoost had the highest ROC-AUC and Random Forest had the highest recall on both splits. The two workflows used different optimisation criteria and potentially different test records. Their scores cannot establish which AI tool is better.

## Run the experiments

Use Python 3.13 from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python chatgpt_model.py
python claude_model.py
```

Windows users can activate the environment with `.venv\Scripts\activate` in Command Prompt. On macOS the XGBoost package may require the OpenMP runtime.

Both scripts use seed 42. The ChatGPT script fits preprocessing within training folds and exports PNG images to [figures](figures). It uses custom NumPy boosting and keeps intermediate data in a temporary folder. The comparison image combines computed results with labelled Claude transcript values. Timings vary across runs.

The Claude script uses scikit-learn and XGBoost. It creates PNG files in `figures/` and local diagnostic tables in `results/claude/`. Its workbook loader was checked. Model training was not verified in this environment. Keep individual predictions private.

## Figures and tables

Open any image to view it at full size. All figures below come from the ChatGPT workflow.

### Exploratory analysis

![01 Outcome and missingness](figures/01_Outcome_and_missingness.png)

![02 Distributions](figures/02_Distributions.png)

![05 pearson](figures/05_pearson.png)

### Model performance

![10 Holdout metrics](figures/10_Holdout_metrics.png)

![11 Confusion counts](figures/11_Confusion_counts.png)

![15 ROC and PR](figures/15_ROC_and_PR.png)

![14 Validation loss](figures/14_Validation_loss.png)

### Data audit and descriptive tables

![03 missing](figures/03_missing.png)

![04 summary](figures/04_summary.png)

![06 spearman](figures/06_spearman.png)

![07 pair counts](figures/07_pair_counts.png)

![08 associations](figures/08_associations.png)

### Validation and uncertainty

![09 Cross-validation](figures/09_Cross-validation.png)

![12 Generalisation and timing](figures/12_Generalisation_and_timing.png)

![13 Paired uncertainty](figures/13_Paired_uncertainty.png)

