"""Step 2: class-conditional age reweighting of the existing linear head."""
from pathlib import Path

import numpy as np
import pandas as pd

from .baseline import load_inputs, predict_breasts, train_head


AGE_GROUPS = ["under_60", "60_or_older"]
WEIGHT_RULE = "N_y / (2 * N_y,a)"


def training_age_rows(manifest_path, manifest):
    """Align age labels with the fixed manifest; return training rows only."""
    ages = pd.read_csv(
        manifest_path,
        usecols=["patient_id", "image_id", "age_group"],
        dtype={"patient_id": str, "image_id": str},
    )
    for key in ["patient_id", "image_id"]:
        np.testing.assert_array_equal(
            ages[key].to_numpy(dtype=str), manifest[key].to_numpy(dtype=str)
        )
    mask = manifest["split"].eq("train").to_numpy()
    rows = manifest.loc[mask, ["patient_id", "split", "cancer"]].copy()
    rows["age_group"] = ages.loc[mask, "age_group"].to_numpy()
    if rows.groupby("patient_id")["age_group"].nunique().gt(1).any():
        raise ValueError("Conflicting age groups within a training patient.")
    return rows


def compute_age_weights(train_rows):
    """Return one weight per training image and document the four stratum totals.

    For cancer label y and age group a, w = N_y / (2*N_y,a).
    The weight sum of each cancer class remains its original image count.
    """
    if train_rows.empty or not train_rows["split"].eq("train").all():
        raise ValueError("Age weights must be estimated using training rows only.")
    if not train_rows["age_group"].isin(AGE_GROUPS).all():
        raise ValueError("Missing or unknown training age group.")
    if not train_rows["cancer"].isin([0, 1]).all():
        raise ValueError("Invalid training cancer label.")

    keys = ["cancer", "age_group"]
    counts = train_rows.groupby(keys).size()
    if len(counts) != 4 or (counts <= 0).any():
        raise ValueError("Both age groups must be represented in each cancer class.")

    class_counts = train_rows.groupby("cancer")["cancer"].transform("size")
    stratum_counts = train_rows.groupby(keys)["cancer"].transform("size")
    weights = (class_counts / (2 * stratum_counts)).to_numpy(dtype=np.float32)

    # Summarize the actual float32 weights used by the training loop.
    table = train_rows[keys].copy()
    table["weight"] = weights.astype(np.float64)
    table = table.groupby(keys, as_index=False).agg(
        training_images=("weight", "size"),
        weight_per_image=("weight", "first"),
        total_weight=("weight", "sum"),
    )

    for cancer in [0, 1]:
        class_table = table.loc[table["cancer"].eq(cancer)]
        n = int(class_table["training_images"].sum())
        np.testing.assert_allclose(
            class_table["total_weight"].to_numpy(),
            [n / 2, n / 2],
            rtol=1e-6,
            atol=1e-6,
        )
    np.testing.assert_allclose(weights.sum(dtype=np.float64), len(train_rows), rtol=1e-6)
    return weights, table


def run_age_reweighted(manifest_path, features_path, output_dir, *,
                       seed, learning_rate, batch_size, epochs):
    """Train the second head; only the training loss weights differ."""
    import torch

    features, manifest = load_inputs(manifest_path, features_path)
    train_rows = training_age_rows(manifest_path, manifest)
    weights, weight_table = compute_age_weights(train_rows)

    head, history, best_epoch = train_head(
        features, manifest,
        seed=seed, learning_rate=learning_rate,
        batch_size=batch_size, epochs=epochs,
        train_weights=weights,
    )
    predictions = predict_breasts(head, features, manifest)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    head_path = output_dir / "age_reweighted_head.pt"
    predictions_path = output_dir / "age_reweighted_breast_predictions.csv"
    torch.save({
        "model_state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
        "seed": seed,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "epochs": epochs,
        "best_epoch": best_epoch,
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
