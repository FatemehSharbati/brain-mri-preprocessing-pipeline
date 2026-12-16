"""Core preprocessing: bias correction, normalization, resampling."""
import numpy as np
import SimpleITK as sitk


def n4_bias_correction(data, mask=None):
    """N4 bias-field correction via SimpleITK.

    data: 3D numpy array (float). mask: optional 3D binary array.
    Returns corrected 3D float32 array.
    """
    img = sitk.GetImageFromArray(np.asarray(data, dtype=np.float32))
    mask_img = None
    if mask is not None:
        mask_img = sitk.GetImageFromArray((np.asarray(mask) > 0).astype(np.uint8))
        mask_img.CopyInformation(img)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    if mask_img is None:
        # SimpleITK has no Execute(image, None) overload: passing the
        # mask through unconditionally crashed the no-mask call — the
        # pipeline's default path — with a TypeError. Use the
        # one-argument overload when there is no mask.
        corrected = corrector.Execute(img)
    else:
        corrected = corrector.Execute(img, mask_img)
    return sitk.GetArrayFromImage(corrected).astype(np.float32)


def zscore_normalize(data, mask=None):
    """Z-score normalization. Returns (normalized, mean, std)."""
    data = np.asarray(data, dtype=np.float32)
    vals = data if mask is None else data[np.asarray(mask) > 0]
    # A single NaN/inf voxel used to poison the mean and std, turning the
    # whole normalized volume NaN. Compute the stats over finite voxels
    # only (the non-finite voxels themselves stay non-finite in the output).
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        # An empty mask (e.g. an over-aggressive skull-strip) used to fail
        # silently: mean/std of an empty array are NaN and the whole volume
        # came out NaN. Fail loudly instead.
        raise ValueError("mask selects no finite voxels — cannot compute mean/std")
    mu = float(vals.mean())
    sigma = float(vals.std() + 1e-8)
    return ((data - mu) / sigma).astype(np.float32), mu, sigma


def resample_isotropic(data, input_spacing=(1.0, 1.0, 1.0), target_spacing=1.0,
                       interpolator=sitk.sitkLinear):
    """Resample a 3D array to isotropic spacing. Returns (array, new_spacing).

    input_spacing is in (x, y, z) physical order — the SimpleITK order,
    which maps to numpy axes (2, 1, 0). A nibabel header's zooms are also
    (x, y, z) in array order, so pass reversed(zooms) to this function.
    """
    # A zero/negative spacing used to flow into SimpleITK and fail deep
    # inside with a cryptic error — or silently produce a nonsense grid.
    # This also guards the CLI: a NIfTI header with a zero zoom, or
    # `--spacing 0`, now fails loudly up front.
    input_spacing = tuple(float(s) for s in input_spacing)
    if len(input_spacing) != 3 or not all(
            np.isfinite(s) and s > 0 for s in input_spacing):
        raise ValueError(
            f"input_spacing must be three positive finite values, got {input_spacing}")
    target_spacing = float(target_spacing)
    if not np.isfinite(target_spacing) or target_spacing <= 0:
        raise ValueError(
            f"target_spacing must be a positive finite value, got {target_spacing}")
    img = sitk.GetImageFromArray(np.asarray(data, dtype=np.float32))
    img.SetSpacing(input_spacing)
    in_size = np.array(img.GetSize(), dtype=float)
    in_spacing = np.array(img.GetSpacing(), dtype=float)
    out_spacing = np.full(3, target_spacing)
    out_size = np.maximum(1, np.round(in_size * in_spacing / out_spacing)).astype(int)
    resampled = sitk.Resample(
        img,
        [int(s) for s in out_size],
        sitk.Transform(),
        interpolator,
        img.GetOrigin(),
        tuple(float(s) for s in out_spacing),
        img.GetDirection(),
        0.0,
        img.GetPixelID(),
    )
    return sitk.GetArrayFromImage(resampled).astype(np.float32), tuple(float(s) for s in out_spacing)
