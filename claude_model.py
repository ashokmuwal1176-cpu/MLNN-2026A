#!/usr/bin/env python3
"""Diabetes outcome analysis: cleaning, EDA, matched-split RF vs XGBoost.

Usage:
    python claude_model.py [workbook.xlsx] [--out results/claude]

Everything (cleaned data, plots, fold scores, predictions, metrics) is written
under --out. Deterministic: all randomness is seeded.
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
TARGET = "Outcome"
RAW_TO_CANON = {  # matched on lower-cased, stripped header prefixes
    "pregnancies": "Pregnancies", "glucose": "Glucose",
    "blood pressure": "BloodPressure", "skin_thickness": "SkinThickness",
    "insulin": "Insulin", "bmi": "BMI", "diabetes_pedigree": "DiabetesPedigreeFunction",
    "age": "Age", "outcome": TARGET,
}
MISSING_TOKENS = {"", "?", "missing", "null", "none", "n/a", "na", "nan"}
UNIT_RE = re.compile(r"\s*(mg/dl|mmhg|kg/m2)\s*$", re.I)
SENTINELS = {-999.0}
ZERO_MEANS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
PLAUSIBLE = {"Age": (0, 120), "Pregnancies": (0, 25)}
POS = {"1", "positive", "pos", "yes", "true"}
NEG = {"0", "negative", "neg", "no", "false"}
FRACTIONS = (0.2, 0.3)
SEED = 42

FIG_HOOK = None  # optional callable(fig, path) used by the notebook to check figures


def canon_columns(cols):
    out = []
    for c in cols:
        key = c.strip().lower()
        match = [v for k, v in RAW_TO_CANON.items() if key.startswith(k)]
        if len(match) != 1:
            raise ValueError(f"Unrecognised column header: {c!r}")
        out.append(match[0])
    return out


def parse_number(raw, log):
    s = str(raw).replace('"', "").strip()
    low = s.lower()
    if low in MISSING_TOKENS:
        log["missing_token"] += 1
        return np.nan
    if low == "zero":
        log["word_zero"] += 1
        return 0.0
    if UNIT_RE.search(s):
        log["unit_suffix"] += 1
        s = UNIT_RE.sub("", s)
    if "," in s:
        log["decimal_comma"] += 1
        s = s.replace(",", ".")
    if str(raw) != str(raw).replace('"', ""):
        log["extra_quotes"] += 1
    try:
        v = float(s)
    except ValueError:
        log["unparseable"] += 1
        return np.nan
    if v in SENTINELS:
        log["sentinel_-999"] += 1
        return np.nan
    return v


def parse_label(raw, log):
    s = str(raw).replace('"', "").strip().lower()
    if s in POS:
        return 1
    if s in NEG:
        return 0
    log["label_unparseable"] += 1
    return np.nan


def load_and_clean(path):
    if Path(path).suffix.lower() == ".xlsx":
        raw = pd.read_excel(path, sheet_name="Data", header=None, dtype=str, keep_default_na=False)
        start = next(i for i, value in enumerate(raw.iloc[:, 0]) if value.strip().lower() == "pregnancies")
        raw.columns = raw.iloc[start].tolist()
        raw = raw.iloc[start+1:].reset_index(drop=True)
    else:
        raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    raw.columns = canon_columns(raw.columns)
    report = {"raw_rows": len(raw), "raw_label_tokens": raw[TARGET].str.strip().value_counts().to_dict()}
    logs, df = {}, pd.DataFrame(index=raw.index)
    for col in FEATURES:
        log = {k: 0 for k in ["missing_token", "word_zero", "unit_suffix", "decimal_comma",
                              "extra_quotes", "unparseable", "sentinel_-999"]}
        df[col] = [parse_number(v, log) for v in raw[col]]
        logs[col] = log
    lab_log = {"label_unparseable": 0}
    df[TARGET] = [parse_label(v, lab_log) for v in raw[TARGET]]
    logs[TARGET] = lab_log

    # Implausible values -> missing
    implaus = {}
    for col, (lo, hi) in PLAUSIBLE.items():
        bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
        implaus[col] = {int(i): float(df.at[i, col]) for i in df.index[bad]}
        df.loc[bad, col] = np.nan
    report["implausible_set_missing"] = implaus

    # Exact duplicates on parsed values (before zero recoding, which is deterministic anyway)
    dup_mask = df.duplicated(keep="first")
    report["duplicate_rows_removed_raw_index"] = [int(i) for i in df.index[dup_mask]]
    report["raw_string_duplicates"] = int(raw.duplicated(keep="first").sum())
    feat_dup = df[FEATURES].duplicated(keep=False) & ~df.duplicated(keep=False)
    report["same_features_conflicting_label_rows"] = int(feat_dup.sum())
    df = df.loc[~dup_mask].reset_index(drop=True)  # row order preserved

    # Physiologically impossible zeros -> missing
    zero_counts = {}
    for col in ZERO_MEANS_MISSING:
        z = df[col] == 0
        zero_counts[col] = int(z.sum())
        df.loc[z, col] = np.nan
    report["zero_coded_missing_after_dedup"] = zero_counts

    if df[TARGET].isna().any():
        raise ValueError("Unparseable outcome labels remain")
    df[TARGET] = df[TARGET].astype(int)
    report["parse_log"] = logs
    report["dedup_rows"] = len(df)
    return df, report


def matched_test_indices(y, fraction):
    rng = np.random.default_rng(SEED)
    parts = [rng.permutation(np.where(y == c)[0])[:int(round(np.sum(y == c) * fraction))]
             for c in (0, 1)]
    return np.sort(np.concatenate(parts))


def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    if FIG_HOOK is not None:
        FIG_HOOK(fig, path)
    plt.close(fig)


def eda(df, out):
    y = df[TARGET]
    names = {0: "Negative (0)", 1: "Positive (1)"}
    cols = {0: "#4C72B0", 1: "#DD8452"}

    # Class balance
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    bars = ax.bar([names[i] for i in counts.index], counts.values, color=[cols[i] for i in counts.index])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v} ({v / len(y):.0%})", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Patients (deduplicated)")
    ax.set_title("Class balance", loc="left", fontsize=9)
    ax.set_ylim(0, counts.max() * 1.18)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, out / "eda_class_balance.png")

    # Missingness by feature and class
    miss = df.groupby(TARGET)[FEATURES].apply(lambda g: g.isna().mean() * 100).T
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    x = np.arange(len(FEATURES))
    for k, c in enumerate((0, 1)):
        ax.bar(x + (k - 0.5) * 0.38, miss[c], width=0.38, color=cols[c], label=names[c],
               hatch=None if c == 0 else "//", edgecolor="white")
    ax.set_xticks(x, FEATURES, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Missing after cleaning (%)")
    ax.set_title("Missingness by feature and outcome", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, out / "eda_missingness.png")

    # Feature distributions
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.8))
    for ax, col in zip(axes.flat, FEATURES):
        vals = df[col].dropna()
        bins = np.histogram_bin_edges(vals, bins=20)
        for c, ls in ((0, "-"), (1, "--")):
            v = df.loc[(y == c) & df[col].notna(), col]
            ax.hist(v, bins=bins, density=True, histtype="step", lw=1.4, color=cols[c], ls=ls,
                    label=names[c])
        ax.set_title(col, fontsize=8, loc="left")
        ax.tick_params(labelsize=7)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes.flat[0].legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle("Feature distributions by outcome (density; missing values omitted)", fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out / "eda_feature_distributions.png")

    # Correlations (Spearman, pairwise complete)
    corr = df[FEATURES + [TARGET]].corr(method="spearman")
    corr.to_csv(out / "correlations_spearman.csv")
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = [c.replace("DiabetesPedigreeFunction", "Pedigree") for c in corr.columns]
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(v) > 0.5 else "black")
    cb = fig.colorbar(im, ax=ax, shrink=0.8, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.set_label("Spearman correlation (pairwise complete)", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    ax.set_title("Feature correlations", loc="left", fontsize=9)
    save(fig, out / "eda_correlations.png")

    # Univariate separability
    uni = []
    for col in FEATURES:
        m = df[col].notna()
        auc = roc_auc_score(y[m], df.loc[m, col])
        uni.append({"feature": col, "n_observed": int(m.sum()), "univariate_auc": auc,
                    "median_neg": df.loc[m & (y == 0), col].median(),
                    "median_pos": df.loc[m & (y == 1), col].median(),
                    "missing_pct_neg": df.loc[y == 0, col].isna().mean() * 100,
                    "missing_pct_pos": df.loc[y == 1, col].isna().mean() * 100})
    uni = pd.DataFrame(uni)
    uni.to_csv(out / "univariate_separability.csv", index=False)
    df[FEATURES].describe().T.to_csv(out / "feature_summary.csv")
    return uni


def model_specs():
    rf = Pipeline([("imputer", SimpleImputer(strategy="median")),
                   ("model", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1))])
    rf_grid = {"imputer__add_indicator": [False, True],
               "model__max_depth": [None, 4, 8],
               "model__min_samples_leaf": [1, 5, 10],
               "model__max_features": ["sqrt", 0.5]}
    xgb = Pipeline([("imputer", SimpleImputer(strategy="median")),
                    ("model", XGBClassifier(random_state=SEED, n_jobs=4, tree_method="hist",
                                            eval_metric="logloss", subsample=0.8,
                                            colsample_bytree=0.8))])
    xgb_grid = {"imputer__add_indicator": [False, True],
                "model__n_estimators": [100, 300],
                "model__max_depth": [2, 3, 4],
                "model__learning_rate": [0.03, 0.1],
                "model__min_child_weight": [1, 5]}
    return {"RandomForest": (rf, rf_grid), "XGBoost": (xgb, xgb_grid)}


def bootstrap_auc(y, p, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(roc_auc_score(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5])


def run_models(df, out):
    X, y = df[FEATURES], df[TARGET].to_numpy()
    preds, folds, metrics, params, cms, rocs, errors = [], [], [], {}, {}, {}, []
    for frac in FRACTIONS:
        test_idx = matched_test_indices(y, frac)
        train_idx = np.setdiff1d(np.arange(len(y)), test_idx)
        pd.DataFrame({"row": test_idx}).to_csv(out / f"test_rows_frac{frac}.csv", index=False)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        for name, (pipe, grid) in model_specs().items():
            gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=1, refit=True)
            gs.fit(X.iloc[train_idx], y[train_idx])
            pd.DataFrame(gs.cv_results_).drop(columns=["params"]).to_csv(
                out / f"cv_results_{name}_frac{frac}.csv", index=False)
            b = gs.best_index_
            for k in range(cv.get_n_splits()):
                folds.append({"test_fraction": frac, "model": name, "fold": k + 1,
                              "roc_auc": gs.cv_results_[f"split{k}_test_score"][b]})
            params[f"{name}_frac{frac}"] = {k: (v if v is not None else "None") for k, v in gs.best_params_.items()}
            p = gs.predict_proba(X.iloc[test_idx])[:, 1]
            yt = y[test_idx]
            yhat = (p >= 0.5).astype(int)
            lo, hi = bootstrap_auc(yt, p)
            cm = confusion_matrix(yt, yhat, labels=[0, 1])
            cms[(frac, name)] = cm
            rocs[(frac, name)] = roc_curve(yt, p)
            metrics.append({"test_fraction": frac, "model": name, "n_train": len(train_idx),
                            "n_test": len(test_idx), "test_pos": int(yt.sum()),
                            "cv_auc_mean": gs.best_score_,
                            "cv_auc_sd": gs.cv_results_["std_test_score"][b],
                            "test_auc": roc_auc_score(yt, p), "test_auc_ci_low": lo, "test_auc_ci_high": hi,
                            "accuracy": accuracy_score(yt, yhat), "precision": precision_score(yt, yhat, zero_division=0),
                            "recall": recall_score(yt, yhat), "specificity": cm[0, 0] / cm[0].sum(),
                            "f1": f1_score(yt, yhat), "brier": brier_score_loss(yt, p),
                            "TN": int(cm[0, 0]), "FP": int(cm[0, 1]), "FN": int(cm[1, 0]), "TP": int(cm[1, 1])})
            for r, t, pr in zip(test_idx, yt, p):
                preds.append({"test_fraction": frac, "model": name, "row": int(r),
                              "true_label": int(t), "positive_probability": float(pr)})
            kind = np.where(yt == yhat, np.where(yt == 1, "TP", "TN"), np.where(yt == 1, "FN", "FP"))
            e = df.iloc[test_idx].copy()
            e.insert(0, "row", test_idx); e.insert(0, "model", name); e.insert(0, "test_fraction", frac)
            e["positive_probability"] = p; e["outcome_type"] = kind
            errors.append(e)
    pd.DataFrame(preds).to_csv(out / "test_predictions.csv", index=False)
    pd.DataFrame(folds).to_csv(out / "cv_fold_scores.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "test_metrics.csv", index=False)
    allpred = pd.concat(errors, ignore_index=True)
    allpred.to_csv(out / "test_rows_with_outcome_type.csv", index=False)
    (out / "best_params.json").write_text(json.dumps(params, indent=2))
    plot_confusions(cms, out)
    plot_rocs(rocs, out)
    return pd.DataFrame(metrics), pd.DataFrame(folds), params, allpred


def plot_confusions(cms, out):
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 5.0))
    for ax, ((frac, name), cm) in zip(axes.flat, sorted(cms.items())):
        ax.imshow(cm, cmap="Blues", vmin=0)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=10,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"], fontsize=8)
        ax.set_yticks([0, 1], ["True 0", "True 1"], fontsize=8)
        ax.set_title(f"{name}, test fraction {frac}", fontsize=8, loc="left")
    fig.suptitle("Confusion matrices at threshold 0.5", fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out / "confusion_matrices.png")


def plot_rocs(rocs, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    styles = {"RandomForest": ("#4C72B0", "-"), "XGBoost": ("#DD8452", "--")}
    for ax, frac in zip(axes, FRACTIONS):
        for name, (c, ls) in styles.items():
            fpr, tpr, _ = rocs[(frac, name)]
            ax.plot(fpr, tpr, color=c, ls=ls, lw=1.5, label=name)
        ax.plot([0, 1], [0, 1], color="#999999", lw=0.8, ls=":")
        ax.set_xlabel("False positive rate", fontsize=8)
        ax.set_title(f"Test fraction {frac}", fontsize=8, loc="left")
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("True positive rate", fontsize=8)
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, out / "roc_curves.png")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", nargs="?", default="data/MLNN_assignment_data_2026A.xlsx")
    ap.add_argument("--out", default="results/claude")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df, report = load_and_clean(a.csv)
    df.insert(0, "row", np.arange(len(df)))
    df.to_csv(out / "cleaned_deduplicated.csv", index=False)
    df = df.drop(columns="row")
    report["class_counts"] = df[TARGET].value_counts().sort_index().to_dict()
    report["missing_counts_after_cleaning"] = df[FEATURES].isna().sum().to_dict()
    report["rows_with_any_missing"] = int(df[FEATURES].isna().any(axis=1).sum())
    uni = eda(df, out)
    metrics, folds, params, allpred = run_models(df, out)
    report["univariate"] = uni.round(4).to_dict(orient="records")
    (out / "cleaning_report.json").write_text(json.dumps(report, indent=2, default=str))
    import shutil
    figures = Path("figures")
    figures.mkdir(exist_ok=True)
    for image in out.glob("*.png"):
        shutil.copyfile(image, figures / ("claude_" + image.name))
    return df, report, uni, metrics, folds, params, allpred


if __name__ == "__main__":
    main()
