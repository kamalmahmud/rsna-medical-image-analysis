import numpy as np
from PIL import Image

IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def normalize_pixels(pixels, photometric):
    """Normalize one image to [0, 1]; correct MONOCHROME1 polarity."""
    image = np.asarray(pixels, dtype=np.float32)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Expected a finite, two-dimensional grayscale image.")
    low, high = float(image.min()), float(image.max())
    if high <= low:
        raise ValueError("Constant-intensity mammogram; review before extraction.")
    image = (image - low) / (high - low)
    if photometric == "MONOCHROME1":
        image = 1.0 - image
    elif photometric != "MONOCHROME2":
        raise ValueError(f"Unexpected PhotometricInterpretation: {photometric}")
    return image.astype(np.float32, copy=False)


def resize_and_pad(image, size=512):
    """Preserve the full field of view and image aspect ratio; pad with black."""
    height, width = image.shape
    scale = min(size / height, size / width)
    new_h = max(1, min(size, round(height * scale)))
    new_w = max(1, min(size, round(width * scale)))
    resized = np.asarray(
        Image.fromarray(image.astype(np.float32, copy=False)).resize(
            (new_w, new_h), resample=Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )
    padded = np.zeros((size, size), dtype=np.float32)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    padded[top:top + new_h, left:left + new_w] = resized
    return padded


def read_dicom(path):
    """Decode native pixels and use the first recorded DICOM window, if present."""
    import pydicom
    try:
        from pydicom.pixels import apply_modality_lut, apply_windowing
    except ImportError:  # Compatibility with pydicom 2.x
        from pydicom.pixel_data_handlers.util import apply_modality_lut, apply_windowing

    ds = pydicom.dcmread(path)
    pixels = ds.pixel_array
    if pixels.ndim != 2:
        raise ValueError(f"Expected a single grayscale frame, got {pixels.shape}")
    pixels = apply_modality_lut(pixels, ds)
    if "WindowCenter" in ds and "WindowWidth" in ds:
        pixels = apply_windowing(pixels, ds, index=0)
    return normalize_pixels(pixels, str(ds.PhotometricInterpretation).upper())


def preprocess_dicom(path, size=512):
    """Return one ImageNet-normalized float32 tensor array of shape (3, size, size)."""
    image = resize_and_pad(read_dicom(path), size=size)
    image = np.repeat(image[None, :, :], 3, axis=0)
    return ((image - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32, copy=False)
