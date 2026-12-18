"""Extract and validate frozen image-only ResNet-18 features."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.prepocessing import preprocess_dicom


def load_manifest(path):
    """Read only the identifiers and fixed split from Step 1.1."""
    manifest = pd.read_csv(path, dtype={"patient_id": str, "image_id": str},
                           usecols=["patient_id", "image_id", "split"])
    if manifest.empty or manifest[["patient_id", "image_id"]].isna().any().any():
        raise ValueError("Empty manifest or missing image/patient identifiers.")
    if manifest.duplicated(["patient_id", "image_id"]).any():
        raise ValueError("Duplicate images in manifest.")
    if manifest["split"].isna().any() or set(manifest["split"]) != {"train", "val", "test"}:
        raise ValueError("Missing or unexpected split assignments.")
    if not manifest.groupby("patient_id")["split"].nunique().eq(1).all():
        raise ValueError("Patient leakage in manifest.")
    return manifest


class CCDataset:
    """returns only a pixel tensor array and row index."""

    def __init__(self, manifest, data_root, image_size):
        self.image_keys = list(manifest[["patient_id", "image_id"]].itertuples(index=False, name=None))
        self.data_root = Path(data_root)
        self.image_size = image_size

    def __len__(self):
        return len(self.image_keys)

    def __getitem__(self, index):
        patient_id, image_id = self.image_keys[index]
        path = self.data_root / "train_images" / patient_id / f"{image_id}.dcm"
        try:
            image = preprocess_dicom(path, size=self.image_size)
        except Exception as exc:
            raise RuntimeError(f"Could not decode/preprocess {path}") from exc
        return image, index


def build_backbone(device):
    """Load official ImageNet weights; freeze all parameters and BN statistics."""
    from torch import nn
    from torchvision.models import resnet18, ResNet18_Weights

    backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = nn.Identity()
    backbone.requires_grad_(False)
    backbone = backbone.to(device).eval()
    assert not any(p.requires_grad for p in backbone.parameters())
    assert not backbone.training
    return backbone


def extract_features(backbone, dataset, device, batch_size, num_workers):
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=device.type == "cuda")
    features = np.empty((len(dataset), 512), dtype=np.float32)
    seen = np.zeros(len(dataset), dtype=bool)

    with torch.inference_mode():
        for batch_num, (images, indices) in enumerate(loader, start=1):
            indices = indices.numpy()
            assert len(np.unique(indices)) == len(indices)
            assert not seen[indices].any(), "Repeated manifest rows."
            output = backbone(images.to(device, non_blocking=True)).cpu().numpy()
            assert output.shape == (len(indices), 512)
            assert np.isfinite(output).all(), "Non-finite features."
            features[indices] = output
            seen[indices] = True
            if batch_num % 100 == 0 or batch_num == len(loader):
                print(f"Processed {seen.sum():,}/{len(dataset):,} images")

    assert seen.all(), "Some eligible images are missing."
    return features


def validate_feature_cache(path, manifest):
    """Ensure the saved array has correct type, shape, values and manifest keys."""
    with np.load(path, allow_pickle=False) as cache:
        assert cache["features"].shape == (len(manifest), 512)
        assert cache["features"].dtype == np.float32
        assert np.isfinite(cache["features"]).all()
        np.testing.assert_array_equal(cache["patient_id"], manifest["patient_id"].to_numpy(dtype=str))
        np.testing.assert_array_equal(cache["image_id"], manifest["image_id"].to_numpy(dtype=str))


def save_feature_cache(path, features, manifest):
    """Save only image-derived vectors and image keys, then validate the output."""
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Feature cache must use the .npz extension.")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, features=features,
             patient_id=manifest["patient_id"].to_numpy(dtype=str),
             image_id=manifest["image_id"].to_numpy(dtype=str))
    validate_feature_cache(path, manifest)


def run_feature_extraction(data_root, manifest_path, output_path, image_size=512,
                           batch_size=16, num_workers=2):
    """Run full-image extraction using the existing patient splits."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU accelerator in Kaggle.")
    if not (Path(data_root) / "train_images").is_dir():
        raise FileNotFoundError("Check the RSNA DATA_ROOT path.")
    device = torch.device("cuda")
    manifest = load_manifest(manifest_path)
    dataset = CCDataset(manifest, data_root, image_size)

    first_train = int(np.flatnonzero(manifest["split"].eq("train").to_numpy())[0])
    sample, _ = dataset[first_train]
    assert sample.shape == (3, image_size, image_size)
    assert sample.dtype == np.float32 and np.isfinite(sample).all()
    print("Preprocessed training image:", sample.shape)

    backbone = build_backbone(device)
    with torch.inference_mode():
        probe = backbone(torch.from_numpy(sample).unsqueeze(0).to(device))
    assert probe.shape == (1, 512)
    print("Feature dimension:", probe.shape[1])

    features = extract_features(backbone, dataset, device, batch_size, num_workers)
    save_feature_cache(output_path, features, manifest)

    return {
        "image_counts": manifest["split"].value_counts().reindex(["train", "val", "test"]),
        "feature_shape": features.shape,
        "cache_path": str(output_path),
    }
