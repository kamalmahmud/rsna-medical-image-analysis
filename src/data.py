import pandas as pd
from sklearn.model_selection import train_test_split

BREAST = ["patient_id", "laterality"]
AGE_GROUPS = ["under_60", "60_or_older"]
SPLITS = ["train", "val", "test"]

def prepare_cohort(raw):
    """Recover unambiguous patient age, then keep known-age CC records."""
    cc = raw.loc[raw["view"].eq("CC")].copy()
    if cc.empty:
        raise ValueError("No CC images found.")
    if raw[["patient_id", "image_id"]].isna().any().any():
        raise ValueError("Missing patient or image identifier.")
    if raw.duplicated(["patient_id", "image_id"]).any():
        raise ValueError("Duplicate patient/image identifiers.")
    if not cc["laterality"].isin(["L", "R"]).all():
        raise ValueError("Unexpected or missing laterality on a CC image.")
    eligible = raw.loc[raw["patient_id"].isin(cc["patient_id"])]
    ages = eligible.groupby("patient_id")["age"]
    if ages.nunique().gt(1).any():
        raise ValueError("Conflicting patient ages. Review before proceeding.")
    cc["patient_age"] = cc["patient_id"].map(ages.first())
    excluded = cc.loc[cc["patient_age"].isna()].copy()
    cc = cc.loc[cc["patient_age"].notna()].copy()
    if cc.empty:
        raise ValueError("No CC images with known patient age.")
    if not cc["cancer"].isin([0, 1]).all():
        raise ValueError("Missing or invalid cancer label on an included CC image.")
    breast_labels = eligible.groupby(BREAST)["cancer"].nunique()
    eligible_breasts = pd.MultiIndex.from_frame(cc[BREAST].drop_duplicates())
    if breast_labels.reindex(eligible_breasts).gt(1).any():
        raise ValueError("Conflicting breast cancer labels. Review before proceeding.")
    cc["age_group"] = cc["patient_age"].map(
        lambda age: "under_60" if age < 60 else "60_or_older"
    )
    return cc, excluded

def patient_split(cc, seed):
    """Stratify by age group and any cancer-positive eligible breast."""
    if seed is None:
        raise ValueError("Choose the split seed before continuing.")
    patients = (
        cc.groupby("patient_id", as_index=False)
        .agg(age_group=("age_group", "first"), patient_cancer=("cancer", "max"))
        .sort_values("patient_id")
    )
    strata = patients["age_group"] + "_" + patients["patient_cancer"].astype(str)
    if strata.nunique() != 4:
        raise ValueError("One or more age/cancer strata are missing.")
    train, rest = train_test_split(
        patients, test_size=0.30, stratify=strata, random_state=seed
    )
    rest_strata = rest["age_group"] + "_" + rest["patient_cancer"].astype(str)
    val, test = train_test_split(
        rest, test_size=0.50, stratify=rest_strata, random_state=seed
    )
    patients = pd.concat(
        [train.assign(split="train"), val.assign(split="val"), test.assign(split="test")],
        ignore_index=True,
    ).sort_values("patient_id")
    if patients["patient_id"].duplicated().any():
        raise AssertionError("Patient leakage.")
    for split in SPLITS:
        groups = patients.loc[patients["split"].eq(split), ["age_group", "patient_cancer"]]
        if len(groups.drop_duplicates()) != 4:
            raise ValueError(f"An age/cancer stratum is absent from {split}. Review the split.")
    cc = cc.merge(patients[["patient_id", "split"]], on="patient_id", how="left", validate="many_to_one")
    if cc["split"].isna().any() or cc.groupby("patient_id")["split"].nunique().gt(1).any():
        raise AssertionError("Missing split or patient leakage.")
    if cc.groupby(BREAST)["split"].nunique().gt(1).any():
        raise AssertionError("Breast leakage.")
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

