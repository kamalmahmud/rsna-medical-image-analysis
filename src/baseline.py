"""Train the image-only linear baseline on cached, frozen ResNet-18 features."""
from pathlib import Path

import numpy as np
import pandas as pd


BREAST = ["patient_id", "laterality"]


def load_inputs(manifest_path, features_path):
    """Load labels and grouping keys separately from the image feature matrix."""
    manifest = pd.read_csv(
        manifest_path,
        usecols=["patient_id", "image_id", "laterality", "split", "cancer"],
        dtype={"patient_id": str, "image_id": str},
    )
    if manifest.empty or manifest.isna().any().any():
        raise ValueError("Empty manifest or missing required fields.")
    if manifest.duplicated(["patient_id", "image_id"]).any():
        raise ValueError("Duplicate images in manifest.")
    if set(manifest["split"]) != {"train", "val", "test"}:
        raise ValueError("Expected the fixed train/val/test split.")
    if manifest.groupby("patient_id")["split"].nunique().gt(1).any():
        raise ValueError("Patient leakage.")
    if not manifest["laterality"].isin(["L", "R"]).all():
        raise ValueError("Unexpected breast laterality.")
    if not manifest["cancer"].isin([0, 1]).all():
        raise ValueError("Cancer labels must be binary.")
    if manifest.groupby(BREAST)["cancer"].nunique().gt(1).any():
        raise ValueError("Conflicting breast cancer labels.")

    with np.load(features_path, allow_pickle=False) as cache:
        features = cache["features"]
        np.testing.assert_array_equal(
            cache["patient_id"], manifest["patient_id"].to_numpy(dtype=str)
        )
        np.testing.assert_array_equal(
            cache["image_id"], manifest["image_id"].to_numpy(dtype=str)
        )
    if features.shape != (len(manifest), 512) or features.dtype != np.float32:
        raise ValueError("Expected a float32 feature matrix with 512 columns.")
    if not np.isfinite(features).all():
        raise ValueError("Non-finite cached features.")
    return features, manifest


def aggregate_breast_scores(image_rows, scores):
    """Average sigmoid probabilities, not logits, for each eligible breast."""
    scores = np.asarray(scores)
    if scores.shape != (len(image_rows),):
        raise ValueError("Expected one probability per image.")
    if not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Invalid image probabilities.")
    rows = image_rows[[*BREAST, "split", "cancer"]].copy()
    rows["score"] = scores
    breasts = rows.groupby(BREAST, as_index=False).agg(
        split=("split", "first"),
        cancer=("cancer", "first"),
        score=("score", "mean"),
        n_images=("score", "size"),
    )
    if len(breasts) != len(rows[BREAST].drop_duplicates()):
        raise AssertionError("Breast prediction count mismatch.")
    if int(breasts["n_images"].sum()) != len(rows):
        raise AssertionError("Image count mismatch after aggregation.")
    return breasts


def train_head(features, manifest, *, seed, learning_rate, batch_size, epochs, train_weights=None):
    """Fit a linear layer with optional train-only weights; select by ordinary validation BCE."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer.")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = manifest["split"].eq("train").to_numpy()
    val = manifest["split"].eq("val").to_numpy()
    labels = manifest["cancer"].to_numpy(dtype=np.float32)
    if len(np.unique(labels[train])) != 2:
        raise ValueError("Both training classes are required.")

    tensors = (
        torch.from_numpy(features[train]),
        torch.from_numpy(labels[train]),
    )
    if train_weights is not None:
        train_weights = np.asarray(train_weights, dtype=np.float32)
        if train_weights.shape != (int(train.sum()),):
            raise ValueError("Expected one weight per training image, in manifest order.")
        if not np.isfinite(train_weights).all() or not (train_weights > 0).all():
            raise ValueError("Training weights must be finite and positive.")
        tensors += (torch.from_numpy(train_weights),)
    train_data = TensorDataset(*tensors)
    loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    x_val = torch.from_numpy(features[val]).to(device)
    y_val = torch.from_numpy(labels[val]).to(device)

    head = nn.Linear(512, 1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(head.parameters(), lr=learning_rate)
    best_loss = float("inf")
    best_state = None
    best_epoch = None
    history = []

    for epoch in range(1, epochs + 1):
        head.train()
        train_loss = 0.0
        for batch in loader:
            x, y = batch[0].to(device), batch[1].to(device)
            optimizer.zero_grad()
            logits = head(x).squeeze(-1)
            if train_weights is None:
                loss = criterion(logits, y)
            else:
                weights = batch[2].to(device)
                per_image_loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, y, reduction="none"
                )
                loss = (weights * per_image_loss).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y)
        train_loss /= len(train_data)

        head.eval()
        with torch.inference_mode():
            val_loss = criterion(head(x_val).squeeze(-1), y_val).item()
        if not np.isfinite(val_loss):
            raise RuntimeError("Non-finite validation loss.")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_state)
    head.eval()
    return head, pd.DataFrame(history), best_epoch


def predict_breasts(head, features, manifest):
    """Generate breast-level probabilities for validation and held-out test only."""
    import torch

    mask = manifest["split"].isin(["val", "test"]).to_numpy()
    device = next(head.parameters()).device
    head.eval()
    with torch.inference_mode():
        x = torch.from_numpy(features[mask]).to(device)
        probabilities = head(x).squeeze(-1).sigmoid().cpu().numpy()
    return aggregate_breast_scores(manifest.loc[mask], probabilities)


def run_baseline(manifest_path, features_path, output_dir, *,
                 seed, learning_rate, batch_size, epochs):
    """Train, save the selected head, and export unthresholded breast scores."""
    import torch

    features, manifest = load_inputs(manifest_path, features_path)
    head, history, best_epoch = train_head(
        features, manifest, seed=seed, learning_rate=learning_rate,
        batch_size=batch_size, epochs=epochs,
    )
    predictions = predict_breasts(head, features, manifest)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    head_path = output_dir / "baseline_head.pt"
    predictions_path = output_dir / "baseline_breast_predictions.csv"
    torch.save({
        "model_state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
        "seed": seed,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "epochs": epochs,
        "best_epoch": best_epoch,
    }, head_path)
    predictions.to_csv(predictions_path, index=False)
    return {
        "history": history,
        "best_epoch": best_epoch,
        "predictions": predictions,
        "head_path": str(head_path),
        "predictions_path": str(predictions_path),
    }
