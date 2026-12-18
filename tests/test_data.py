"""Validate the CSV outputs from Step 1.1 against the original RSNA train.csv.

Usage:
    python tests/test_data_outputs.py --train-csv /path/to/train.csv --artifacts-dir /path/to/artifacts
"""
import argparse
from math import ceil
from pathlib import Path

import pandas as pd

IDS = ["patient_id", "image_id"]
BREAST = ["patient_id", "laterality"]
SPLITS = ["train", "val", "test"]
AGE_GROUPS = ["under_60", "60_or_older"]


def read_csv(path):
    return pd.read_csv(path, dtype={"patient_id": str, "image_id": str})


def validate_outputs(train_csv, artifacts_dir):
    raw = read_csv(train_csv)
    manifest = read_csv(artifacts_dir / "cc_image_manifest.csv")
    patients = read_csv(artifacts_dir / "patient_splits.csv")
    reported = pd.read_csv(artifacts_dir / "cohort_statistics.csv")

    # 1. Exact eligible CC cohort, including all images from known-age patients.
    cc = raw.loc[raw["view"].eq("CC")].copy()
    eligible_raw = raw.loc[raw["patient_id"].isin(cc["patient_id"])]
    ages = eligible_raw.groupby("patient_id")["age"]
    assert not ages.nunique().gt(1).any(), "Conflicting patient ages"
    cc["patient_age"] = cc["patient_id"].map(ages.first())
    cc = cc.loc[cc["patient_age"].notna()].copy()
    cc["age_group"] = cc["patient_age"].map(lambda age: AGE_GROUPS[int(age >= 60)])
    cols = IDS + ["laterality", "age", "patient_age", "age_group", "density", "cancer"]
    assert not manifest.duplicated(IDS).any(), "Duplicate manifest images"
    pd.testing.assert_frame_equal(
        manifest[cols].sort_values(IDS).reset_index(drop=True),
        cc[cols].sort_values(IDS).reset_index(drop=True),
        check_dtype=False,
    )
    assert manifest["cancer"].isin([0, 1]).all(), "Invalid cancer labels"
    assert not manifest.groupby(BREAST)["cancer"].nunique().gt(1).any(), "Conflicting breast labels"
    print("PASS: CC cohort, age groups, age recovery, density and cancer labels")

    # 2. Correct patient membership and no patient/breast leakage.
    assert not patients["patient_id"].duplicated().any(), "Duplicate patient assignments"
    assert set(patients["patient_id"]) == set(cc["patient_id"]), "Wrong patient cohort"
    assert patients["split"].isin(SPLITS).all(), "Invalid patient split"
    assignment = patients.set_index("patient_id")["split"]
    assert manifest["split"].eq(manifest["patient_id"].map(assignment)).all(), "Image split disagrees with patient split"
    assert manifest.groupby("patient_id")["split"].nunique().eq(1).all(), "Patient leakage"
    assert manifest.groupby(BREAST)["split"].nunique().eq(1).all(), "Breast leakage"
    print("PASS: patient and breast leakage checks")

    # 3. Expected patient counts for the approved two-stage 70/15/15 split.
    n = len(patients)
    remaining = ceil(0.30 * n)
    test_size = ceil(0.50 * remaining)
    expected = {"train": n - remaining, "val": remaining - test_size, "test": test_size}
    assert patients["split"].value_counts().to_dict() == expected, "Incorrect patient split sizes"
    patient_groups = manifest.groupby("patient_id").agg(
        age_group=("age_group", "first"), patient_cancer=("cancer", "max"), split=("split", "first")
    )
    for split in SPLITS:
        strata = patient_groups.loc[patient_groups["split"].eq(split), ["age_group", "patient_cancer"]]
        assert len(strata.drop_duplicates()) == 4, f"Missing age/cancer stratum in {split}"
    print("PASS: split sizes and all four strata represented")

    # 4. Independently reconstruct and compare the requested cohort statistics.
    rows = []
    for split in SPLITS:
        for age_group in AGE_GROUPS:
            group = manifest.loc[manifest["split"].eq(split) & manifest["age_group"].eq(age_group)]
            breasts = group.drop_duplicates(BREAST)
            rows.append({
                "split": split,
                "age_group": age_group,
                "patients": group["patient_id"].nunique(),
                "breasts": len(breasts),
                "positive_breasts": int(breasts["cancer"].sum()),
                "missing_age_records": int(group["age"].isna().sum()),
                "missing_density_records": int(group["density"].isna().sum()),
            })
    expected_stats = pd.DataFrame(rows)
    keys = ["split", "age_group"]
    pd.testing.assert_frame_equal(
        reported[expected_stats.columns].sort_values(keys).reset_index(drop=True),
        expected_stats.sort_values(keys).reset_index(drop=True),
        check_dtype=False,
    )
    print("PASS: all reported cohort statistics")
    print("All data output checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", required=True, type=Path)
    parser.add_argument("--artifacts-dir", required=True, type=Path)
    args = parser.parse_args()
    validate_outputs(args.train_csv, args.artifacts_dir)
