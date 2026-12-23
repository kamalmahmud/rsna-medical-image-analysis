import pandas as pd
from sklearn.model_selection import train_test_split

BREAST = ["patient_id", "laterality"]
AGE_GROUPS = ["under_60", "60_or_older"]
SPLITS = ["train", "val", "test"]

def prepare_cohort(raw):
    # 1. Select CC images
    cc = raw.loc[raw["view"] == "CC"].copy()
    if cc.empty:
        raise ValueError("No CC images found.")
    # 2. Validate identifiers and laterality
    if raw[["patient_id", "image_id"]].isna().any().any():
        raise ValueError("Missing patient or image identifier.")

    if raw.duplicated(["patient_id", "image_id"]).any():
        raise ValueError("Duplicate patient/image identifiers.")

    if not cc["laterality"].isin(["L", "R"]).all():
        raise ValueError("Unexpected or missing laterality on a CC image.")

    # 3. Validate age consistency across patient records
    eligible = raw.loc[raw["patient_id"].isin(cc["patient_id"])]
    if (eligible.groupby("patient_id")["age"].nunique() > 1).any():
        raise ValueError("Conflicting patient ages. Review before proceeding.")

    # 4. Exclude patients with missing CC age; do not recover or impute age
    unknown_age_patients = cc.loc[cc["age"].isna(), "patient_id"]
    known_age = ~cc["patient_id"].isin(unknown_age_patients)

    # Keep the existing manifest column without changing the recorded age
    cc["patient_age"] = cc["age"]

    excluded = cc.loc[~known_age].copy()
    cc = cc.loc[known_age].copy()

    if cc.empty:
        raise ValueError("No CC images with known patient age.")

    # 5. Validate cancer labels
    if not cc["cancer"].isin([0, 1]).all():
        raise ValueError("Missing or invalid cancer label on an included CC image.")

    breast_labels = eligible.groupby(BREAST)["cancer"].nunique()
    included_breasts = cc.set_index(BREAST).index.unique()

    if (breast_labels.reindex(included_breasts) > 1).any():
        raise ValueError("Conflicting breast cancer labels. Review before proceeding.")

    # 6. Assign age groups
    cc["age_group"] = cc["patient_age"].map(
        lambda age: "under_60" if age < 60 else "60_or_older"
    )

    return cc, excluded

def patient_split(cc, seed):

    if seed is None:
        raise ValueError("Choose the split seed before continuing.")

    # Create one row per patient
    patients = (
        cc.groupby("patient_id", as_index=False)
        .agg(
            age_group=("age_group", "first"),
            patient_cancer=("cancer", "max")
        )
        .sort_values("patient_id")
    )

    # Create age/cancer strata
    strata = (
        patients["age_group"] + "_" +
        patients["patient_cancer"].astype(str)
    )

    if strata.nunique() != 4:
        raise ValueError("One or more age/cancer strata are missing.")

    # Split into 70% training and 30% remaining
    train, rest = train_test_split(
        patients,
        test_size=0.30,
        stratify=strata,
        random_state=seed
    )

    # Split remaining patients into 15% validation and 15% testing
    val, test = train_test_split(
        rest,
        test_size=0.50,
        stratify=strata.loc[rest.index],
        random_state=seed
    )

    # Combine patient assignments
    patients = pd.concat(
        [
            train.assign(split="train"),
            val.assign(split="val"),
            test.assign(split="test")
        ],
        ignore_index=True
    ).sort_values("patient_id")

    # Ensure all four strata exist in each split
    for split in SPLITS:
        groups = patients.loc[
            patients["split"] == split,
            ["age_group", "patient_cancer"]
        ]

        if len(groups.drop_duplicates()) != 4:
            raise ValueError(
                f"An age/cancer stratum is absent from {split}."
            )

    # Assign each image its patient's split
    cc = cc.merge(
        patients[["patient_id", "split"]],
        on="patient_id",
        how="left",
        validate="many_to_one"
    )

    if cc["split"].isna().any():
        raise AssertionError("Missing split.")

    return cc, patients[["patient_id", "split"]]

def cohort_statistics(cc):
    """Required counts by split and age group; missing counts refer to raw rows."""
    rows = []
    for split in SPLITS:
        for age_group in AGE_GROUPS:
            group = cc.loc[cc["split"].eq(split) & cc["age_group"].eq(age_group)]
            rows.append({
                "split": split,
                "age_group": age_group,
                "patients": group["patient_id"].nunique(),
                "breasts": len(group[BREAST].drop_duplicates()),
                "positive_breasts": len(group.loc[group["cancer"].eq(1), BREAST].drop_duplicates()),
                "missing_age_records": int(group["age"].isna().sum()),
                "missing_density_records": int(group["density"].isna().sum()),
            })
    return pd.DataFrame(rows)

