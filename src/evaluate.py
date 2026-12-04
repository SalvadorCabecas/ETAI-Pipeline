"""
Evaluation on the development set: stratified k-fold cross-validation of the whole pipeline
on several metrics, out-of-fold probabilities and reports, a fairness check and a paired
comparison of two models. The locked test set is never used here.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import classification_report, confusion_matrix, fbeta_score, get_scorer, make_scorer
from sklearn.model_selection import cross_validate


def build_scorers(metrics: list) -> dict:
    """
    {name: scorer} for scikit-learn metric names (`accuracy`, `roc_auc`, ...), plus `fbeta_<beta>`
    (e.g. `fbeta_2`: recall weighted twice as much as precision).
    """
    scorers = {}
    for name in metrics:
        if name.startswith("fbeta_"):
            scorers[name] = make_scorer(fbeta_score, beta=float(name.split("_", 1)[1]), zero_division=0)
        else:
            scorers[name] = get_scorer(name)
    return scorers


def cross_validate_pipeline(pipeline, X, y, cv, scorers: dict, selection_metric: str, n_jobs: int = 1):
    """
    Fits a fresh copy of `pipeline` (preprocessing included) on each fold's training part and
    scores it on that fold's validation part, on every metric in `scorers`.

    Returns (fold_scores, oof_proba):
      - fold_scores: one row per fold with the validation score of every metric, plus the
        train score and train-validation gap of `selection_metric`;
      - oof_proba: out-of-fold probability of the positive class for every row, from the
        fold model that did not train on it. With time-ordered folds the first block is never
        validated, and its rows stay NaN.
    """
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=scorers, return_train_score=True,
                            return_estimator=True, return_indices=True, n_jobs=n_jobs)
    fold_scores = pd.DataFrame({"fold": range(1, cv.get_n_splits() + 1)})
    fold_scores["train"] = scores[f"train_{selection_metric}"]
    fold_scores["validation"] = scores[f"test_{selection_metric}"]
    fold_scores["gap"] = fold_scores["train"] - fold_scores["validation"]
    for name in scorers:
        fold_scores[name] = scores[f"test_{name}"]

    oof_proba = np.full(len(X), np.nan)
    for model, val_idx in zip(scores["estimator"], scores["indices"]["test"]):
        oof_proba[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]
    return fold_scores, oof_proba


def cv_report(fold_scores: pd.DataFrame, metrics: list, selection_metric: str, title: str) -> str:
    """Per-fold table and the mean and std of every metric, as text."""
    lines = [
        f"{title} ({len(fold_scores)} stratified folds, selection metric: {selection_metric})",
        "",
        fold_scores.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        fold_scores[metrics].agg(["mean", "std"]).T.to_string(float_format=lambda v: f"{v:.3f}"),
        f"\n{selection_metric}: train-validation gap mean = {fold_scores['gap'].mean():+.3f}",
    ]
    return "\n".join(lines)


def corrected_paired_test(scores_a, scores_b, test_train_ratio: float) -> dict:
    """
    Corrected paired t-test (Nadeau & Bengio, 2003) for two models scored on the same CV folds.
    Folds share most of their training rows, so their scores are correlated and the plain
    t-test is overconfident; the variance of the differences is inflated by `test_train_ratio`
    (validation rows / training rows per fold: 1 / (k - 1) for k-fold).

    Returns the mean difference (a - b), the folds where a scores higher, t and the two-sided
    p-value.
    """
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    k = len(diff)
    se = np.sqrt((1 / k + test_train_ratio) * diff.var(ddof=1))
    t = float(diff.mean() / se) if se > 0 else 0.0
    p_value = float(2 * stats.t.sf(abs(t), df=k - 1))
    return {"mean_diff": float(diff.mean()), "wins": f"{int((diff > 0).sum())}/{k}", "t": t, "p_value": p_value}


def oof_classification_report(y_true, oof_proba, threshold: float = 0.5) -> str:
    """
    Confusion matrix and classification report of the out-of-fold predictions, as text.
    Rows without an out-of-fold prediction (NaN: the first block of time-ordered folds) are left out.
    """
    has_pred = ~np.isnan(oof_proba)
    y_true, oof_proba = np.asarray(y_true)[has_pred], oof_proba[has_pred]
    y_pred = (oof_proba >= threshold).astype(int)
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred), index=["true 0", "true 1"],
                      columns=["predicted 0", "predicted 1"])
    return (f"Out-of-fold predictions, development set (threshold {threshold}):\n\n"
            f"{cm.to_string()}\n\n{classification_report(y_true, y_pred, zero_division=0)}")


def fairness_report(y_true, oof_proba, extras: pd.DataFrame, sensitive_attr: str = "race",
                    threshold: float = 0.5, benchmark: dict = None) -> str:
    """
    False positive rate (share of rows with target 0 that were predicted 1) per group of
    `sensitive_attr`, for the model's out-of-fold predictions and, if `benchmark` is given,
    for an existing score on the same rows: `benchmark["column"]` counts as predicted 0 when
    its value is in `benchmark["negative_values"]`, and 1 otherwise (for COMPAS: `score_text`
    other than "Low"). Rows with an unknown group are reported as "unknown". A simple check,
    not a full audit.
    """
    df = extras.copy()
    df[sensitive_attr] = df[sensitive_attr].astype(object).fillna("unknown")
    df["y_true"] = pd.Series(y_true).values
    df["y_pred_model"] = (oof_proba >= threshold).astype(int)
    df = df[~np.isnan(np.asarray(oof_proba, dtype=float))]       # rows never validated (time-ordered folds)
    scores = [("Our model", "y_pred_model")]
    if benchmark and benchmark.get("column") in df.columns:
        df["y_pred_benchmark"] = (~df[benchmark["column"]].isin(benchmark.get("negative_values", []))).astype(int)
        scores.append((benchmark.get("label", benchmark["column"]), "y_pred_benchmark"))

    lines = [
        f"False positive rate by {sensitive_attr} (development set, out-of-fold)",
        "(share of rows with target 0 that were predicted 1)",
        "",
    ]
    for label, col in scores:
        lines.append(f"  {label}:")
        for group, g in df.groupby(sensitive_attr):
            negatives = g[g["y_true"] == 0]
            if len(negatives) == 0:
                continue
            fpr = (negatives[col] == 1).mean()
            lines.append(f"    {group:<20s} FPR = {fpr:.2f}  (n={len(negatives)})")
        lines.append("")
    return "\n".join(lines)


def anomaly_report(pipeline, X, y, n_top: int = 5, top_share: float = 0.05) -> str:
    """
    Who the fitted anomaly detector flags, on the rows it was fitted on: the `n_top` most
    unusual rows (original values, target and score), and the target rate among the most
    unusual `top_share` of rows against the rest. Reads only, so it doesn't change the model.
    For LOF, the training rows are scored without counting each row as its own neighbour.
    """
    detector = pipeline.named_steps["anomaly"]
    if detector.method == "lof":
        scores = -detector.detector_.negative_outlier_factor_
    else:
        scores = detector.transform(pipeline.named_steps["prep"].transform(X))[:, -1]
    scores = pd.Series(scores, index=X.index, name="anomaly_score")
    y = pd.Series(np.asarray(y), index=X.index)
    cut = scores.quantile(1 - top_share)
    top, rest = y[scores >= cut], y[scores < cut]
    lines = [f"Anomaly scores ({detector.method}) on the {len(X)} rows the final model was fitted on",
             f"  score: median {scores.median():.3f}, 95th percentile {cut:.3f}, max {scores.max():.3f}",
             f"  target rate: most unusual {top_share:.0%} ({len(top)} rows) {top.mean():.2f}, "
             f"the rest {rest.mean():.2f}",
             f"  {n_top} most unusual rows:"]
    shown = X.loc[scores.nlargest(n_top).index].copy()
    shown.insert(0, "anomaly_score", scores.loc[shown.index].round(3))
    shown["target"] = y.loc[shown.index]
    lines.append(shown.to_string())
    return "\n".join(lines) + "\n"
