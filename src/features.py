from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights
from tqdm import tqdm

from src.prepocessing import preprocess_dicom

KEYS = ["patient_id", "image_id"]
SPLITS = ["train", "val", "test"]


def load_manifest(path):
    return pd.read_csv(path, usecols=KEYS + ["split"],
                       dtype={key: str for key in KEYS})

def build_backbone(device):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()
    return model.requires_grad_(False).to(device).eval()

class MammogramDataset(Dataset):
    """Prepare one image on the CPU, without initializing CUDA in workers."""

    def __init__(self, paths, image_size):
        self.paths = paths
        self.image_size = image_size
    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        try:
            return preprocess_dicom(path, size=self.image_size, gpu_plugin=None)
        except Exception as exc:
            raise RuntimeError(f"Could not decode/preprocess {path}") from exc


def extract_features(model, paths, device, image_size, batch_size, num_workers=2):
    loader = DataLoader(
        MammogramDataset(paths, image_size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        timeout=120 if num_workers > 0 else 0,
    )

    features = np.empty((len(paths), 512), dtype=np.float32)
    start = 0
    print("Waiting for first image batch...", flush=True)
    with torch.inference_mode(), tqdm(
        total=len(paths), desc="Extracting features", unit="image", file=sys.stdout
    ) as progress:
        for batch in loader:
            end = start + len(batch)
            batch = batch.to(device, non_blocking=True)
            output = model(batch).cpu().numpy()
            if output.shape != (end - start, 512) or not np.isfinite(output).all():
                raise ValueError("Invalid ResNet features.")
            features[start:end] = output
            progress.update(end - start)
            start = end

    return features


def run_feature_extraction(data_root, manifest_path, output_path, image_size=512,
                           batch_size=16, num_workers=2):
    """Create one 512-dimensional feature vector per validated manifest image."""

    image_dir = Path(data_root) / "train_images"
    output_path = Path(output_path)

    print("Loading manifest...", flush=True)
    manifest = load_manifest(manifest_path)
    paths = [image_dir / patient / f"{image}.dcm"
             for patient, image in manifest[KEYS].itertuples(index=False, name=None)]
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)
    print(f"Images: {len(paths):,}; CPU preprocessing workers: {num_workers}", flush=True)

    print("Loading pretrained ResNet-18...", flush=True)
    model = build_backbone(device)
    print("ResNet-18 ready.", flush=True)
    features = extract_features(model, paths, device, image_size, batch_size, num_workers)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, features=features,
             patient_id=manifest["patient_id"].to_numpy(dtype=str),
             image_id=manifest["image_id"].to_numpy(dtype=str))

    return {
        "image_counts": manifest["split"].value_counts().reindex(SPLITS),
        "feature_shape": features.shape,
        "cache_path": str(output_path.resolve()),
    }
