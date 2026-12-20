"""Step 3: breast-level evaluation using validation-selected thresholds."""
from pathlib import Path
import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


BREAST = ["patient_id", "laterality"]
AGE_GROUPS = ["under_60", "60_or_older"]
MODELS = ["baseline", "age_reweighted"]


def load_breast_predictions(manifest_path, baseline_path, reweighted_path):
    """Check both prediction files against the fixed val/test breast cohort."""
    manifest = pd.read_csv(
        manifest_path,
        usecols=["patient_id", "image_id", "laterality", "split", "cancer", "age_group"],
        dtype={"patient_id": str, "image_id": str},
    )
    if manifest.empty or manifest.isna().any().any():
        raise ValueError("Empty manifest or missing required metadata.")
    if manifest.duplicated(["patient_id", "image_id"]).any():
        raise ValueError("Duplicate images in manifest.")
    if set(manifest["split"]) != {"train", "val", "test"}:
        raise ValueError("Expected the original train/val/test split.")
    if manifest.groupby("patient_id")["split"].nunique().gt(1).any():
        raise ValueError("Patient leakage in manifest.")
    if not manifest["age_group"].isin(AGE_GROUPS).all():
        raise ValueError("Unexpected age group.")
    if manifest.groupby("patient_id")["age_group"].nunique().gt(1).any():
        raise ValueError("Conflicting age groups within a patient.")
    if not manifest["laterality"].isin(["L", "R"]).all():
        raise ValueError("Unexpected breast laterality.")
    if not manifest["cancer"].isin([0, 1]).all():
        raise ValueError("Expected binary cancer labels.")
    if manifest.groupby(BREAST)["cancer"].nunique().gt(1).any():
        raise ValueError("Conflicting cancer labels within a breast.")

    breasts = (
        manifest.loc[manifest["split"].isin(["val", "test"])]
        .groupby(BREAST, as_index=False)
        .agg(
            split=("split", "first"),
            cancer=("cancer", "first"),
            age_group=("age_group", "first"),
            n_images=("image_id", "size"),
        )
    )

    for model, path in zip(MODELS, [baseline_path, reweighted_path]):
        pred = pd.read_csv(
            path,
            usecols=[*BREAST, "split", "cancer", "n_images", "score"],
            dtype={"patient_id": str},
        )
        if pred.isna().any().any() or pred.duplicated(BREAST).any():
            raise ValueError(f"{model}: missing values or duplicate breasts.")
        score = pred["score"].to_numpy(dtype=float)
        if not np.isfinite(score).all() or not ((score >= 0) & (score <= 1)).all():
            raise ValueError(f"{model}: invalid probabilities.")

        score_col = f"{model}_score"
        pred = pred.rename(columns={"score": score_col})
        breasts = breasts.merge(
            pred, on=BREAST, how="outer", validate="one_to_one",
            suffixes=("", "_csv"), indicator=True,
        )
        if not breasts["_merge"].eq("both").all():
            raise ValueError(f"{model}: prediction keys differ from fixed manifest.")
        for col in ["split", "cancer", "n_images"]:
            if not breasts[col].eq(breasts[f"{col}_csv"]).all():
                raise ValueError(f"{model}: mismatch in {col}.")
        breasts = breasts.drop(columns=["_merge", "split_csv", "cancer_csv", "n_images_csv"])
    return breasts


def select_threshold(y_true, scores, target_sensitivity):
    """Highest score threshold achieving at least the target pooled sensitivity."""
    if not 0 < target_sensitivity <= 1:
        raise ValueError("target_sensitivity must be in (0, 1].")
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    positives = scores[y_true == 1]
    if len(positives) == 0:
        raise ValueError("No positive breasts in validation.")
    required_tp = math.ceil(target_sensitivity * len(positives))
    threshold = float(np.sort(positives)[-required_tp])
    # A score exactly equal to the threshold is classified as positive.
    achieved_sensitivity = float((positives >= threshold).mean())
    return threshold, achieved_sensitivity


def error_rates(y_true, predictions):
    """Confusion counts with class-specific denominators."""
    positive = np.asarray(y_true) == 1
    predicted_positive = np.asarray(predictions) == 1
    tp = int(np.sum(positive & predicted_positive))
    fn = int(np.sum(positive & ~predicted_positive))
    fp = int(np.sum(~positive & predicted_positive))
    tn = int(np.sum(~positive & ~predicted_positive))
    if tp + fn == 0 or tn + fp == 0:
        raise ValueError("Both cancer classes are required for FNR and FPR.")
    return {
        "breasts": tp + fn + fp + tn,
        "positive_breasts": tp + fn,
        "negative_breasts": fp + tn,
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "FNR": fn / (tp + fn),
        "FPR": fp / (fp + tn),
    }


def bootstrap_fnr(test, n_bootstrap, confidence_level, seed):
    """Paired patient-cluster bootstrap with fixed model-specific predictions.

    Count positives and false negatives within each patient/age cell first.
    Sampling these patient totals is equivalent to including all their breasts
    (with multiplicity) whenever a patient is sampled.
    """
    if not isinstance(n_bootstrap, int) or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be a positive integer.")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between zero and one.")
    if not test["split"].eq("test").all():
        raise ValueError("Bootstrap must use the test cohort only.")

    patient_idx, patient_ids = pd.factorize(test["patient_id"], sort=True)
    group_idx = test["age_group"].map({a: i for i, a in enumerate(AGE_GROUPS)}).to_numpy(dtype=int)
    n_patients = len(patient_ids)
    positives = test["cancer"].eq(1).to_numpy()
    positive_counts = np.zeros((n_patients, len(AGE_GROUPS)), dtype=np.int64)
    np.add.at(positive_counts, (patient_idx, group_idx), positives.astype(np.int64))
    fn_counts = np.zeros((n_patients, len(AGE_GROUPS), len(MODELS)), dtype=np.int64)
    for i, model in enumerate(MODELS):
        fn = positives & test[f"{model}_prediction"].eq(0).to_numpy()
        np.add.at(fn_counts[:, :, i], (patient_idx, group_idx), fn.astype(np.int64))

    # Use the same resampled patients for both models.
    rng = np.random.default_rng(seed)
    gaps, worst = [], []
    for _ in range(n_bootstrap):
        sampled = rng.integers(0, n_patients, size=n_patients)
        denominator = positive_counts[sampled].sum(axis=0)
        if (denominator == 0).any():
            # FNR is undefined if a resample has no positives in an age group.
            continue
        rates = fn_counts[sampled].sum(axis=0) / denominator[:, None]
        gaps.append(np.abs(rates[0] - rates[1]))
        worst.append(rates.max(axis=0))

    if not gaps:
        raise RuntimeError("No bootstrap resamples contain positives in both age groups.")
    alpha = 1 - confidence_level
    percentiles = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    gap_ci = np.percentile(gaps, percentiles, axis=0)
    worst_ci = np.percentile(worst, percentiles, axis=0)
    rows = []
    for i, model in enumerate(MODELS):
        rows.append({
            "model": model,
            "FNR_gap_CI_low": gap_ci[0, i],
            "FNR_gap_CI_high": gap_ci[1, i],
            "worst_FNR_CI_low": worst_ci[0, i],
            "worst_FNR_CI_high": worst_ci[1, i],
        })
    return pd.DataFrame(rows), len(gaps)


def run_evaluation(manifest_path, baseline_path, reweighted_path, output_dir, *,
                   target_sensitivity, n_bootstrap, confidence_level, seed):
    """Evaluate exactly the requested metrics using saved breast-level scores."""
    breasts = load_breast_predictions(manifest_path, baseline_path, reweighted_path)
    val_mask = breasts["split"].eq("val")
    test_mask = breasts["split"].eq("test")
    overall_rows, age_rows = [], []

    for model in MODELS:
        score_col = f"{model}_score"
        pred_col = f"{model}_prediction"
        threshold, val_sensitivity = select_threshold(
            breasts.loc[val_mask, "cancer"],
            breasts.loc[val_mask, score_col],
            target_sensitivity,
        )
        # Freeze the threshold; apply it identically to both test age groups.
        breasts[pred_col] = breasts[score_col].ge(threshold).astype(int)
        test = breasts.loc[test_mask]
        rates = []
        for age_group in AGE_GROUPS:
            group = test.loc[test["age_group"].eq(age_group)]
            metrics = error_rates(group["cancer"], group[pred_col])
            age_rows.append({"model": model, "age_group": age_group, **metrics})
            rates.append(metrics["FNR"])

        worst_group = (
            "tie" if rates[0] == rates[1] else AGE_GROUPS[int(np.argmax(rates))]
        )
        overall_rows.append({
            "model": model,
            "threshold": threshold,
            "validation_sensitivity": val_sensitivity,
            "AUROC": roc_auc_score(test["cancer"], test[score_col]),
            "AUPRC_AP": average_precision_score(test["cancer"], test[score_col]),
            "FNR_gap": abs(rates[0] - rates[1]),
            "worst_age_group": worst_group,
            "worst_FNR": max(rates),
        })

    ci, valid_bootstrap = bootstrap_fnr(
        breasts.loc[test_mask], n_bootstrap, confidence_level, seed
    )
    overall = pd.DataFrame(overall_rows).merge(ci, on="model", validate="one_to_one")
    age_metrics = pd.DataFrame(age_rows)

    # One combined breast-level prediction CSV, for the required project delivery
    # and for reuse of the identical predictions in the subsequent density analysis.
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "breast_predictions.csv"
    breasts.to_csv(predictions_path, index=False)

    return {
        "overall": overall,
        "age_metrics": age_metrics,
        "valid_bootstrap": valid_bootstrap,
        "predictions_path": str(predictions_path),
    }
