from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

BREAST = ["patient_id", "laterality"]

def load_inputs(manifest_path, features_path):
    """Load the validated manifest and check alignment with cached image features."""
    manifest = pd.read_csv(
        manifest_path,
        usecols=["patient_id", "image_id", "laterality", "split", "cancer", "age_group"],
        dtype={"patient_id": str, "image_id": str},
    )
    with np.load(features_path, allow_pickle=False) as cache:
        features = cache["features"]
        if features.shape != (len(manifest), 512) or features.dtype != np.float32:
            raise ValueError("Expected one float32 512-dimensional feature vector per image.")
        if not np.isfinite(features).all():
            raise ValueError("Feature cache contains non-finite values.")
        np.testing.assert_array_equal(
            cache["patient_id"], manifest["patient_id"].to_numpy(dtype=str)
        )
        np.testing.assert_array_equal(
            cache["image_id"], manifest["image_id"].to_numpy(dtype=str)
        )
    return features, manifest

def aggregate_breast_scores(image_rows, scores):
    """Average image probabilities for each breast."""
    rows = image_rows[[*BREAST, "split", "cancer"]].assign(score=scores)
    return rows.groupby(BREAST, as_index=False).agg(
        split=("split", "first"),
        cancer=("cancer", "first"),
        score=("score", "mean"),
        n_images=("score", "size"),
    )
def class_weights(manifest):
    """N / (2 * N_y), from training images only."""
    train = manifest.loc[manifest["split"].eq("train")]
    n_y = train.groupby("cancer")["cancer"].transform("size")
    return (len(train) / (2 * n_y)).to_numpy(dtype=np.float32)

def train_head(features, manifest, *, seed, learning_rate, batch_size, epochs, train_weights=None,weight_decay=0.0,head_fn = None):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train = manifest["split"].eq("train").to_numpy()
    val = manifest["split"].eq("val").to_numpy()
    labels = manifest["cancer"].to_numpy(dtype=np.float32)

    # Baseline: every image has weight 1. Reweighted: use the supplied age weights.
    weights = np.ones(train.sum(), dtype=np.float32)
    if train_weights is not None:
        weights = np.asarray(train_weights, dtype=np.float32)
    if np.unique(labels[train]).size != 2 or epochs < 1:
        raise ValueError("Training requires both cancer classes and at least one epoch.")

    train_data = TensorDataset(
        torch.from_numpy(features[train]),
        torch.from_numpy(labels[train]),
        torch.from_numpy(weights),
    )
    loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    x_val = torch.from_numpy(features[val]).to(device)
    y_val = torch.from_numpy(labels[val]).to(device)

    head = (head_fn() if head_fn else nn.Linear(512, 1)).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=learning_rate,
                                 weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    best_loss = float("inf")
    history = []

    for epoch in range(1, epochs + 1):
        head.train()
        train_loss = 0.0

        for x, y, w in loader:
            x, y, w = x.to(device), y.to(device), w.to(device)
            optimizer.zero_grad()
            loss = (criterion(head(x).squeeze(-1), y) * w).mean()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y)

        train_loss /= len(train_data)
        head.eval()
        with torch.inference_mode():
            val_loss = criterion(head(x_val).squeeze(-1), y_val).mean().item()

        if not np.isfinite([train_loss, val_loss]).all():
            raise RuntimeError("Non-finite training or validation loss.")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        # Select the best epoch using unweighted validation loss.
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = deepcopy(head.state_dict())

    head.load_state_dict(best_state)
    return head.eval(), pd.DataFrame(history), best_epoch


def predict_breasts(head, features, manifest):

    mask = manifest["split"].isin(["val", "test"]).to_numpy()
    device = next(head.parameters()).device
    head.eval()
    with torch.inference_mode():
        x = torch.from_numpy(features[mask]).to(device)
        scores = head(x).squeeze(-1).sigmoid().cpu().numpy()
    return aggregate_breast_scores(manifest.loc[mask], scores)


def run_baseline(manifest_path, features_path, output_dir, *,
                 seed, learning_rate, batch_size, epochs):

    features, manifest = load_inputs(manifest_path, features_path)
    head, history, best_epoch = train_head(
        features, manifest, seed=seed, learning_rate=learning_rate,
        batch_size=batch_size, epochs=epochs,
        train_weights=class_weights(manifest),
    )
    predictions = predict_breasts(head, features, manifest)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    head_path = output_dir / "baseline_head.pt"
    predictions_path = output_dir / "baseline_breast_predictions.csv"

    torch.save({
        "model_state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
        "seed": seed, "learning_rate": learning_rate,
        "batch_size": batch_size, "epochs": epochs, "best_epoch": best_epoch,
    }, head_path)
    predictions.to_csv(predictions_path, index=False)

    return {
        "history": history,
        "best_epoch": best_epoch,
        "predictions": predictions,
        "head_path": str(head_path),
        "predictions_path": str(predictions_path),
    }
