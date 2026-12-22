"""Exploratory age comparison within recorded breast density groups."""
import numpy as np
import pandas as pd

from .evaluation import AGE_GROUPS, BREAST, MODELS,_confusion_rates


DENSITY_GROUPS = ["A/B", "C/D"]
DENSITY_MAP = {"A": "A/B", "B": "A/B", "C": "C/D", "D": "C/D"}


def load_test_rows(manifest_path, predictions_path):
    """Load the fixed test cohort and the already thresholded predictions."""
    manifest = pd.read_csv(
        manifest_path,
        usecols=[*BREAST, "image_id", "split", "cancer", "age_group", "density"],
        dtype={"patient_id": str, "image_id": str},
    )

    pred_cols = [f"{model}_prediction" for model in MODELS]
    pred = pd.read_csv(
        predictions_path,
        usecols=[*BREAST, "split", "cancer", "age_group", "n_images", *pred_cols],
        dtype={"patient_id": str},
    )

    return (
        manifest.loc[manifest["split"].eq("test")].copy(),
        pred.loc[pred["split"].eq("test")].copy()
    )


def subgroup_error_rates(y_true, predictions):
    """Return confusion counts; report undefined rates when a class is absent."""
    return _confusion_rates(y_true, predictions)


def summarize_density(test):
    """Compare both age groups separately in A/B and C/D density strata."""
    age_rows, gap_rows = [], []
    for density_group in DENSITY_GROUPS:
        for model in MODELS:
            fnrs = []
            for age_group in AGE_GROUPS:
                subgroup = test.loc[
                    test["density_group"].eq(density_group)
                    & test["age_group"].eq(age_group)
                ]
                metrics = subgroup_error_rates(subgroup["cancer"], subgroup[f"{model}_prediction"])
                age_rows.append({
                    "density_group": density_group,
                    "model": model,
                    "age_group": age_group,
                    **metrics,
                })
                fnrs.append(metrics["FNR"])
            defined = np.isfinite(fnrs).all()
            gap_rows.append({
                "density_group": density_group,
                "model": model,
                "FNR_under_60": fnrs[0],
                "FNR_60_or_older": fnrs[1],
                "FNR_gap": abs(fnrs[0] - fnrs[1]) if defined else np.nan,
            })
    return pd.DataFrame(age_rows), pd.DataFrame(gap_rows)


def attach_density(test_images, test_predictions):
    """Resolve density from eligible CC images, then join one row per breast."""
    images = test_images.copy()
    images["density_group"] = images["density"].map(DENSITY_MAP)
    unknown = images["density"].notna() & images["density_group"].isna()
    if unknown.any():
        labels = images.loc[unknown, "density"].unique().tolist()
        raise ValueError(f"Unexpected recorded density labels: {labels}")

    groups = images.groupby(BREAST)
    conflicts = groups["density_group"].nunique(dropna=True).gt(1)
    if conflicts.any():
        raise ValueError(
            f"{int(conflicts.sum())} test breast(s) have conflicting A/B and C/D "
            "density groups across eligible CC images. Review before proceeding."
        )

    # first() takes the first non-missing value. All recorded groups in a
    # breast have already been checked for agreement; all-missing stays missing.
    breasts = (
        images.groupby(BREAST, as_index=False)
        .agg(
            split=("split", "first"),
            cancer=("cancer", "first"),
            age_group=("age_group", "first"),
            n_images=("image_id", "size"),
            density_group=("density_group", "first"),
        )
    )
    joined = breasts.merge(
        test_predictions, on=BREAST, how="outer", validate="one_to_one",
        suffixes=("", "_csv"), indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("Test prediction keys differ from the fixed manifest.")
    for col in ["split", "cancer", "age_group", "n_images"]:
        if not joined[col].eq(joined[f"{col}_csv"]).all():
            raise ValueError(f"Test prediction metadata mismatch: {col}.")
    return joined.drop(columns=["_merge", "split_csv", "cancer_csv", "age_group_csv", "n_images_csv"])


def run_density_analysis(manifest_path, predictions_path):
    """Analyze test breasts with recorded density using unchanged predictions."""
    test_images, test_predictions = load_test_rows(manifest_path, predictions_path)
    test = attach_density(test_images, test_predictions)
    known = test["density_group"].notna()

    coverage = pd.DataFrame([
        {
            "density_status": label,
            "breasts": int(mask.sum()),
            "positive_breasts": int(test.loc[mask, "cancer"].sum()),
        }
        for label, mask in [("recorded", known), ("missing", ~known)]
    ])
    age_metrics, age_gaps = summarize_density(test.loc[known])
    return {
        "coverage": coverage,
        "age_metrics": age_metrics,
        "age_gaps": age_gaps,
    }
