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


JPEG2000_LOSSLESS = "1.2.840.10008.1.2.4.90"


def register_gpu_decoder():
    """Register nvImageCodec once in each isolated GPU process."""
    from nvidia.nvimgcodec.tools.dicom import pydicom_plugin
    from pydicom.pixels import get_decoder

    pydicom_plugin.register()
    plugins = get_decoder(JPEG2000_LOSSLESS).available_plugins
    gpu_plugin = next((p for p in plugins if "nvimgcodec" in p), None)
    if gpu_plugin is None:
        raise RuntimeError("nvImageCodec JPEG 2000 decoder is unavailable.")
    return gpu_plugin


def decode_pixels(ds, gpu_plugin):
    """Use the validated GPU codec only for lossless JPEG 2000."""
    from pydicom.pixels import get_decoder, pixel_array

    uid = ds.file_meta.TransferSyntaxUID
    if uid == JPEG2000_LOSSLESS and gpu_plugin is not None:
        return pixel_array(ds, decoding_plugin=gpu_plugin)
    if uid.is_compressed:
        # Explicitly exclude nvImageCodec for other formats, even after registration.
        plugins = get_decoder(uid).available_plugins
        cpu_plugins = [p for p in plugins if "nvimgcodec" not in p]
        if not cpu_plugins:
            raise RuntimeError(f"No CPU decoder available for {uid}.")
        plugin = "pylibjpeg" if "pylibjpeg" in cpu_plugins else cpu_plugins[0]
        return pixel_array(ds, decoding_plugin=plugin)
    return pixel_array(ds)


def read_dicom(path, gpu_plugin=None):
    """Decode native pixels and use the first recorded DICOM window, if present."""
    import pydicom
    from pydicom.pixels import apply_modality_lut, apply_windowing

    ds = pydicom.dcmread(path)
    pixels = decode_pixels(ds, gpu_plugin)
    if pixels.ndim != 2:
        raise ValueError(f"Expected a single grayscale frame, got {pixels.shape}")
    pixels = apply_modality_lut(pixels, ds)
    if "WindowCenter" in ds and "WindowWidth" in ds:
        pixels = apply_windowing(pixels, ds, index=0)
    return normalize_pixels(pixels, str(ds.PhotometricInterpretation).upper())


def preprocess_dicom(path, size=512, gpu_plugin=None):
    """Return one ImageNet-normalized float32 tensor array of shape (3, size, size)."""
    image = resize_and_pad(read_dicom(path, gpu_plugin=gpu_plugin), size=size)
    image = np.repeat(image[None, :, :], 3, axis=0)
    return ((image - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32, copy=False)
