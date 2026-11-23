"""Smoke tests on synthetic data — no downloads needed."""
import numpy as np
import pytest

from src.io import load_nifti, save_nifti
from src.preprocess import zscore_normalize, resample_isotropic
from src.qc import volume_stats, save_montage
from src.registration import register_to_template


def _phantom(shape=(48, 48, 32), seed=0):
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    ball = ((xx - shape[2] / 2) ** 2 + (yy - shape[1] / 2) ** 2
            + (zz - shape[0] / 2) ** 2) < (min(shape) / 3) ** 2
    return (ball.astype(np.float32) * 100 + rng.normal(0, 5, shape)).astype(np.float32)


def test_normalize():
    data = _phantom()
    normed, mu, sigma = zscore_normalize(data)
    assert abs(normed.mean()) < 1e-4, normed.mean()
    assert abs(normed.std() - 1.0) < 1e-3, normed.std()


def test_normalize_empty_mask_raises():
    # An empty mask (e.g. an over-aggressive skull-strip) must fail loudly
    # instead of silently returning a NaN volume.
    data = _phantom()
    with pytest.raises(ValueError, match="no voxels"):
        zscore_normalize(data, mask=np.zeros(data.shape, dtype=bool))


def test_volume_stats_empty_mask_raises():
    data = _phantom()
    with pytest.raises(ValueError, match="no finite voxels"):
        volume_stats(data, mask=np.zeros(data.shape, dtype=bool))


def test_resample():
    data = _phantom()
    out, spacing = resample_isotropic(data, input_spacing=(2.0, 2.0, 2.0),
                                      target_spacing=1.0)
    assert out.ndim == 3
    assert out.shape[0] > data.shape[0]  # finer grid -> more voxels


def test_resample_anisotropic_spacing():
    # Physical extent must drive the output grid, not an assumed 1mm spacing:
    # numpy (48, 48, 32) with (2, 2, 3)mm voxels -> physical (64, 96, 144)mm
    # -> 1mm isotropic grid of numpy shape (144, 96, 64).
    data = _phantom()
    out, spacing = resample_isotropic(data, input_spacing=(2.0, 2.0, 3.0),
                                      target_spacing=1.0)
    assert spacing == (1.0, 1.0, 1.0)
    assert out.shape == (144, 96, 64), out.shape


def test_resample_nifti_zooms_must_be_reversed():
    # A NIfTI volume with shape (10, 20, 30) and header zooms (zx, zy, zz)
    # = (1, 2, 3) mm spans (10, 40, 90) mm. resample_isotropic takes spacing
    # in SimpleITK (x, y, z) order, which maps to numpy axes (2, 1, 0) — so
    # the pipeline must pass reversed(zooms) = (3, 2, 1); passing the zooms
    # straight through swaps the x/z extents to (30, 40, 30).
    data = _phantom(shape=(10, 20, 30))
    out, spacing = resample_isotropic(data, input_spacing=(3.0, 2.0, 1.0),
                                      target_spacing=1.0)
    assert spacing == (1.0, 1.0, 1.0)
    assert out.shape == (10, 40, 90), out.shape


def test_resample_invalid_spacing_raises():
    # A zero/negative spacing must fail loudly here, not deep inside
    # SimpleITK with a cryptic error (or a silently nonsense grid).
    data = _phantom()
    with pytest.raises(ValueError, match="target_spacing"):
        resample_isotropic(data, target_spacing=0)
    with pytest.raises(ValueError, match="target_spacing"):
        resample_isotropic(data, target_spacing=-1.0)
    with pytest.raises(ValueError, match="input_spacing"):
        resample_isotropic(data, input_spacing=(1.0, 0.0, 1.0))


def test_register_invalid_transform_type_raises():
    # An unknown transform name used to silently fall through to rigid —
    # a typo like "affin" would run the wrong transform with no complaint.
    data = _phantom()
    with pytest.raises(ValueError, match="transform_type"):
        register_to_template(data, data, transform_type="similarity")


def test_qc(tmp_path):
    data = _phantom()
    stats = volume_stats(data)
    assert stats["snr_estimate"] > 0
    png = save_montage(data, tmp_path / "montage.png", n_slices=4)
    assert png.exists()


def test_io_roundtrip(tmp_path):
    data = _phantom()
    p = save_nifti(data, np.eye(4), tmp_path / "test.nii.gz")
    back, affine, _ = load_nifti(p)
    assert back.shape == data.shape
    assert np.allclose(affine, np.eye(4))
