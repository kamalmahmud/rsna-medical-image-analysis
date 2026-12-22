import dicomsdl
import numpy as np
import pydicom
import torch
import torch.nn.functional as F
from pydicom.pixels import apply_modality_lut, apply_windowing


def read_dicom_pixels(path):
    """Read metadata and decode unscaled stored pixel values on the CPU."""
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    pixels = dicomsdl.open(str(path)).pixelData(storedvalue=True)

    if pixels.shape != (int(ds.Rows), int(ds.Columns)) or pixels.dtype.itemsize > 2:
        raise ValueError("Expected a single grayscale frame with at most 16-bit pixels.")

    return ds, pixels


def prepare_dicom(path):
    """Decode and calculate a small intensity lookup table on the CPU."""
    ds, pixels = read_dicom_pixels(path)
    limits = np.iinfo(pixels.dtype)
    values = np.arange(limits.min, limits.max + 1, dtype=np.int32)

    lut = apply_modality_lut(values, ds)
    lut = apply_windowing(lut, ds)

    photometric = str(ds.PhotometricInterpretation).upper()
    if photometric not in ("MONOCHROME1", "MONOCHROME2"):
        raise ValueError(f"Unexpected PhotometricInterpretation: {photometric}")

    # int32 preserves unsigned 16-bit values and is safe for multiprocessing.
    return pixels.astype(np.int32), lut.astype(np.float32), limits.min, photometric == "MONOCHROME1"


def preprocess_gpu(pixels, lut, offset, invert, device, size=512):
    """Window, normalize, resize, pad and apply ImageNet normalization on GPU."""
    indices = pixels.to(device, dtype=torch.long, non_blocking=True)
    if offset:
        indices.sub_(offset)
    image = lut.to(device, non_blocking=True)[indices]
    del indices

    low, high = torch.aminmax(image)
    if high <= low:
        raise ValueError("Constant-intensity mammogram.")

    image = (image - low) / (high - low)
    if invert:
        image = 1 - image

    h, w = image.shape
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))

    image = F.interpolate(
        image[None, None], size=(nh, nw),
        mode="bilinear", align_corners=False, antialias=True
    )

    top, left = (size - nh) // 2, (size - nw) // 2
    image = F.pad(image, (left, size - nw - left, top, size - nh - top))

    image = image[0].expand(3, -1, -1)
    mean = image.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = image.new_tensor([0.229, 0.224, 0.225])[:, None, None]

    return (image - mean) / std
