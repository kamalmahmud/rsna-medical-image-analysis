from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights
from tqdm import tqdm
from src.preprocessing import prepare_dicom, preprocess_gpu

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
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        try:
            return prepare_dicom(path)
        except Exception as exc:
            raise RuntimeError(f"Could not prepare {path}") from exc

def extract_features(model, paths, device, image_size=512,
                     batch_size=16, num_workers=2):
    # Raw mammograms have different shapes. Load them individually,
    # then batch after GPU resizing. Keep the decode queue small.
    loader = DataLoader(
        MammogramDataset(paths),
        batch_size=None,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=1 if num_workers else None,
        timeout=120 if num_workers else 0,
    )

    features = np.empty((len(paths), 512), dtype=np.float32)
    batch = []
    start = 0

    print("Decoding first image...", flush=True)
    with torch.inference_mode(), tqdm(
        loader, total=len(paths), desc="Extracting features",
        unit="image", file=sys.stdout
    ) as progress:
        for pixels, lut, offset, invert in progress:
            batch.append(preprocess_gpu(
                pixels, lut, offset, invert, device, image_size
            ))

            if len(batch) == batch_size or start + len(batch) == len(paths):
                end = start + len(batch)
                features[start:end] = model(torch.stack(batch)).cpu().numpy()
                batch.clear()
                start = end

    return features


def run_feature_extraction(data_root, manifest_path, output_path,
                           image_size=512, batch_size=16, num_workers=2):

    manifest = load_manifest(manifest_path)
    image_dir = Path(data_root) / "train_images"
    paths = [
        image_dir / patient / f"{image}.dcm"
        for patient, image in manifest[KEYS].itertuples(index=False, name=None)
    ]

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)
    print(f"Images: {len(paths):,}; CPU decoding workers: {num_workers}", flush=True)

    model = build_backbone(device)
    features = extract_features(
        model, paths, device, image_size, batch_size, num_workers
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, features=features,
             patient_id=manifest["patient_id"].to_numpy(dtype=str),
             image_id=manifest["image_id"].to_numpy(dtype=str))

    return {
        "image_counts": manifest["split"].value_counts().reindex(SPLITS),
        "feature_shape": features.shape,
        "cache_path": str(output_path.resolve()),
    }
