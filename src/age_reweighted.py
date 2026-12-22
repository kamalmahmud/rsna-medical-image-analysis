"""Train the same linear head using class-conditional age weights."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .baseline import load_inputs, predict_breasts, train_head


AGE_GROUPS = ["under_60", "60_or_older"]
WEIGHT_RULE = "N_y / (2 * N_y,a)"


def training_age_rows(manifest_path, manifest):
    """Read age groups in the same order as the cached features."""
    keys = ["patient_id", "image_id"]
    ages = pd.read_csv(
        manifest_path, usecols=keys + ["age_group"],
        dtype={"patient_id": str, "image_id": str},
    )
    pd.testing.assert_frame_equal(ages[keys], manifest[keys])

    rows = manifest.assign(age_group=ages["age_group"])
    return rows.loc[rows["split"].eq("train"), ["patient_id", "split", "cancer", "age_group"]]


def compute_age_weights(train_rows):
    """Balance age groups within each cancer class, using training images only."""
    if train_rows.empty or not train_rows["split"].eq("train").all():
        raise ValueError("Age weights require training rows only.")
    if not train_rows["age_group"].isin(AGE_GROUPS).all() or not train_rows["cancer"].isin([0, 1]).all():
        raise ValueError("Invalid age group or cancer label.")

    groups = ["cancer", "age_group"]
    if train_rows.groupby(groups).ngroups != 4:
        raise ValueError("Both age groups must appear in each cancer class.")

    # Each age group receives half of its cancer class's original total weight.
    class_counts = train_rows.groupby("cancer")["cancer"].transform("size")
    group_counts = train_rows.groupby(groups)["cancer"].transform("size")
    weights = (class_counts / (2 * group_counts)).to_numpy(dtype=np.float32)

    # Report the actual weights used in training.
    table = train_rows[groups].assign(weight=weights.astype(np.float64))
    table = table.groupby(groups, as_index=False).agg(
        training_images=("weight", "size"),
        weight_per_image=("weight", "first"),
        total_weight=("weight", "sum"),
    )
    return weights, table


def run_age_reweighted(manifest_path, features_path, output_dir, *,
                       seed, learning_rate, batch_size, epochs):

    features, manifest = load_inputs(manifest_path, features_path)
    weights, weight_table = compute_age_weights(training_age_rows(manifest_path, manifest))

    # Same training procedure as the baseline, with the age weights added.
    head, history, best_epoch = train_head(
        features, manifest, seed=seed, learning_rate=learning_rate,
        batch_size=batch_size, epochs=epochs, train_weights=weights,
    )
    predictions = predict_breasts(head, features, manifest)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    head_path = output_dir / "age_reweighted_head.pt"
    predictions_path = output_dir / "age_reweighted_breast_predictions.csv"

    torch.save({
        "model_state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
        "seed": seed, "learning_rate": learning_rate,
        "batch_size": batch_size, "epochs": epochs, "best_epoch": best_epoch,
        "weighting_rule": WEIGHT_RULE,
        "weight_table": weight_table.to_dict(orient="records"),
    }, head_path)
    predictions.to_csv(predictions_path, index=False)

    return {
        "weight_table": weight_table,
        "history": history,
        "best_epoch": best_epoch,
        "predictions": predictions,
        "head_path": str(head_path),
        "predictions_path": str(predictions_path),
    }
