"""Extract and validate frozen image-only ResNet-18 features."""
import argparse
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.prepocessing import preprocess_dicom, register_gpu_decoder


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
    """Map-style PyTorch dataset; returns only a pixel tensor array and row index."""

    def __init__(self, manifest, data_root, image_size, gpu_plugin):
        self.image_keys = list(manifest[["patient_id", "image_id"]].itertuples(index=False, name=None))
        self.data_root = Path(data_root)
        self.image_size = image_size
        self.gpu_plugin = gpu_plugin

    def __len__(self):
        return len(self.image_keys)

    def __getitem__(self, index):
        patient_id, image_id = self.image_keys[index]
        path = self.data_root / "train_images" / patient_id / f"{image_id}.dcm"
        try:
            image = preprocess_dicom(path, size=self.image_size, gpu_plugin=self.gpu_plugin)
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


def extract_features(backbone, dataset, device, batch_size):
    """Extract exactly one 512-dimensional vector for each manifest row."""
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, pin_memory=device.type == "cuda")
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


def run_gpu_worker(data_root, manifest_path, output_path, image_size, batch_size, rank):
    """One shard, one visible GPU; GPU decoding stays in this process."""
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each worker must see exactly one CUDA device.")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)

    manifest = load_manifest(manifest_path).iloc[rank::2].reset_index(drop=True)
    gpu_plugin = register_gpu_decoder()
    dataset = CCDataset(manifest, data_root, image_size, gpu_plugin)
    backbone = build_backbone(device)
    features = extract_features(backbone, dataset, device, batch_size)
    save_feature_cache(output_path, features, manifest)


def _stream_worker_output(process, rank):
    for line in process.stdout:
        print(f"[GPU {rank}] {line.rstrip()}", flush=True)


def _run_workers(data_root, manifest_path, shard_paths, image_size, batch_size, gpu_ids):
    """Use separate Python interpreters with disjoint CUDA visibility."""
    repo_root = Path(__file__).resolve().parents[1]
    processes, readers = [], []
    try:
        for rank, gpu_id in enumerate(gpu_ids):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu_id
            args = [
                sys.executable, "-u", "-m", "src.features",
                "--data-root", str(data_root),
                "--manifest-path", str(manifest_path),
                "--output-path", str(shard_paths[rank]),
                "--image-size", str(image_size),
                "--batch-size", str(batch_size),
                "--rank", str(rank),
            ]
            process = subprocess.Popen(
                args, cwd=repo_root, env=env, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
            processes.append(process)
            reader = threading.Thread(
                target=_stream_worker_output, args=(process, rank), daemon=True
            )
            reader.start()
            readers.append(reader)

        while True:
            statuses = [p.poll() for p in processes]
            for rank, status in enumerate(statuses):
                if status is not None and status != 0:
                    raise RuntimeError(f"GPU worker {rank} failed (exit {status}).")
            if all(status == 0 for status in statuses):
                break
            time.sleep(0.5)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for reader in readers:
            reader.join()
        for process in processes:
            process.stdout.close()


def merge_shards(shard_paths, manifest):
    """Validate each shard's image keys and restore the exact manifest order."""
    features = np.empty((len(manifest), 512), dtype=np.float32)
    for rank, path in enumerate(shard_paths):
        validate_feature_cache(path, manifest.iloc[rank::2])
        with np.load(path, allow_pickle=False) as shard:
            features[rank::2] = shard["features"]
    return features


def run_feature_extraction(data_root, manifest_path, output_path, image_size=512,
                           batch_size=16):
    """Extract full-image features on two GPUs, without changing the split."""
    import torch
    from torchvision.models import ResNet18_Weights

    if torch.cuda.device_count() != 2:
        raise RuntimeError("Select GPU T4 x2 in Kaggle.")
    data_root = Path(data_root).resolve()
    manifest_path = Path(manifest_path).resolve()
    output_path = Path(output_path).resolve()
    if not (data_root / "train_images").is_dir():
        raise FileNotFoundError("Check the RSNA DATA_ROOT path.")
    if output_path.suffix != ".npz":
        raise ValueError("Feature cache must use the .npz extension.")
    manifest = load_manifest(manifest_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Respect an existing CUDA_VISIBLE_DEVICES mapping rather than assuming IDs.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpu_ids = visible.split(",") if visible else ["0", "1"]
    if len(gpu_ids) != 2 or len(set(gpu_ids)) != 2:
        raise RuntimeError(f"Expected two distinct visible GPU IDs, got {gpu_ids}.")

    # Cache official weights once before launching two workers.
    ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)
    with tempfile.TemporaryDirectory(prefix="cc_shards_", dir=output_path.parent) as tmp:
        shard_paths = [Path(tmp) / f"shard_{rank}.npz" for rank in range(2)]
        _run_workers(data_root, manifest_path, shard_paths, image_size, batch_size, gpu_ids)
        features = merge_shards(shard_paths, manifest)
        # Publish only a complete, validated cache.
        staged_path = Path(tmp) / "cc_features.npz"
        save_feature_cache(staged_path, features, manifest)
        staged_path.replace(output_path)

    return {
        "image_counts": manifest["split"].value_counts().reindex(["train", "val", "test"]),
        "feature_shape": features.shape,
        "cache_path": str(output_path),
    }


if __name__ == "__main__":
    # Entry point for the two isolated subprocesses, not notebook logic.
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--image-size", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--rank", type=int, choices=[0, 1], required=True)
    run_gpu_worker(**vars(parser.parse_args()))
