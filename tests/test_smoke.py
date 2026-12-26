"""Smoke tests on synthetic data — no downloads needed."""
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from src.io import load_nifti, save_nifti
from src.preprocess import n4_bias_correction, zscore_normalize, resample_isotropic
from src.qc import volume_stats, save_montage, write_html_report
from src.registration import register_to_template


def test_n4_without_mask():
    # The no-mask call used to crash: SimpleITK has no Execute(image, None)
    # overload, so the pipeline's default path (bias correction on, no
    # mask) died with a TypeError before doing any work.
    data = _phantom()
    out = n4_bias_correction(data)
    assert out.shape == data.shape
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    # N4 removes a smooth bias field, it does not rescale the volume.
    assert abs(float(out.mean()) - float(data.mean())) < 0.2 * float(data.mean())


def test_n4_with_mask():
    data = _phantom()
    mask = (data > 20).astype(np.uint8)
    out = n4_bias_correction(data, mask=mask)
    assert out.shape == data.shape
    assert np.isfinite(out).all()


def test_pipeline_cli_default_path_runs_bias_correction(tmp_path):
    # End-to-end with the defaults (bias correction on): this is the
    # README quickstart path, and it crashed before the N4 fix above.
    data = _phantom(shape=(10, 20, 30))
    in_path = tmp_path / "sub-01_T1w.nii.gz"
    nib.save(nib.Nifti1Image(data, np.diag([1.0, 2.0, 3.0, 1.0])), str(in_path))
    out_dir = tmp_path / "out"
    repo_root = Path(__file__).resolve().parents[1]
    r = subprocess.run(
        [sys.executable, "-m", "src.pipeline", "--input", str(in_path),
         "--output-dir", str(out_dir), "--spacing", "1.0"],
        cwd=repo_root, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (out_dir / "preprocessed.nii.gz").exists()
    assert (out_dir / "qc_report.html").exists()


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
    with pytest.raises(ValueError, match="no finite voxels"):
        zscore_normalize(data, mask=np.zeros(data.shape, dtype=bool))


def test_normalize_ignores_nonfinite_voxels():
    # One NaN voxel used to poison the mean/std and turn the whole
    # normalized volume NaN. Stats must come from the finite voxels;
    # only the non-finite voxel itself stays NaN.
    data = _phantom()
    data[0, 0, 0] = np.nan
    data[0, 0, 1] = np.inf
    normed, mu, sigma = zscore_normalize(data)
    assert np.isfinite(mu) and np.isfinite(sigma)
    assert np.isnan(normed[0, 0, 0])
    finite = np.isfinite(normed)
    assert finite.sum() == data.size - 2
    assert abs(normed[finite].mean()) < 1e-4, normed[finite].mean()
    assert abs(normed[finite].std() - 1.0) < 1e-3, normed[finite].std()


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


def test_register_two_level_pyramid():
    # The smoothing sigmas were hardcoded to three levels, so any
    # shrink_factors of another length crashed inside SimpleITK.
    data = _phantom(shape=(24, 24, 24))
    out, _ = register_to_template(data, data, shrink_factors=(2, 1),
                                  iterations=5)
    assert out.shape == data.shape
    assert np.isfinite(out).all()
    with pytest.raises(ValueError, match="shrink_factors"):
        register_to_template(data, data, shrink_factors=())
    with pytest.raises(ValueError, match="shrink_factors"):
        register_to_template(data, data, shrink_factors=(2, 0))


def test_register_invalid_iterations_raises():
    # iterations=0 used to be accepted silently — the optimizer never ran
    # and the output was just the centered initial alignment dressed up
    # as a registration. Negative values crashed inside SimpleITK.
    data = _phantom(shape=(16, 16, 16))
    for bad in (0, -5, 2.5):
        with pytest.raises(ValueError, match="iterations"):
            register_to_template(data, data, iterations=bad)


def test_qc(tmp_path):
    data = _phantom()
    stats = volume_stats(data)
    assert stats["snr_estimate"] > 0
    png = save_montage(data, tmp_path / "montage.png", n_slices=4)
    assert png.exists()


def test_montage_contrast_ignores_nonfinite_voxels(tmp_path):
    # One NaN voxel used to poison the percentile contrast window
    # (vmin=vmax=NaN), so the montage came out blank even though the
    # rest of the volume is fine.
    import matplotlib.image as mpimg

    data = _phantom()
    data[0, 0, 0] = np.nan
    data[0, 0, 1] = np.inf
    png = save_montage(data, tmp_path / "montage.png", n_slices=4)
    img = mpimg.imread(png)
    # A blank (NaN-window) montage is near-uniform; a real one varies.
    assert img.std() > 0.1, img.std()
    with pytest.raises(ValueError, match="no finite voxels"):
        save_montage(np.full((8, 8, 8), np.nan, dtype=np.float32),
                     tmp_path / "empty.png")


def test_html_report_escapes_title_and_stats(tmp_path):
    # The report title carries the input filename, so markup characters
    # in it must not break (or inject into) the generated page.
    out = write_html_report({"a<b": "x&y"}, "montage.png",
                            tmp_path / "report.html",
                            title="QC — sub<01>.nii.gz")
    page = out.read_text(encoding="utf-8")
    assert "sub&lt;01&gt;.nii.gz" in page
    assert "<01>" not in page
    assert "a&lt;b" in page
    assert "x&amp;y" in page


def test_pipeline_cli_keeps_output_affine_in_step(tmp_path):
    # End-to-end: an anisotropic phantom (zooms 1 x 2 x 3 mm) run through
    # the CLI must come out 1mm isotropic — correct shape AND a header
    # whose zooms actually say 1mm. The affine used to be passed through
    # unchanged, so the output file claimed the input voxel sizes.
    data = _phantom(shape=(10, 20, 30))
    in_path = tmp_path / "sub-01_T1w.nii.gz"
    nib.save(nib.Nifti1Image(data, np.diag([1.0, 2.0, 3.0, 1.0])), str(in_path))
    out_dir = tmp_path / "out"
    repo_root = Path(__file__).resolve().parents[1]
    r = subprocess.run(
        [sys.executable, "-m", "src.pipeline", "--input", str(in_path),
         "--output-dir", str(out_dir), "--no-bias", "--spacing", "1.0"],
        cwd=repo_root, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out_img = nib.load(str(out_dir / "preprocessed.nii.gz"))
    assert out_img.shape == (10, 40, 90), out_img.shape
    assert np.allclose(out_img.header.get_zooms()[:3], (1.0, 1.0, 1.0)), \
        out_img.header.get_zooms()[:3]
    assert (out_dir / "qc_report.html").exists()


def test_io_roundtrip(tmp_path):
    data = _phantom()
    p = save_nifti(data, np.eye(4), tmp_path / "test.nii.gz")
    back, affine, _ = load_nifti(p)
    assert back.shape == data.shape
    assert np.allclose(affine, np.eye(4))


def test_io_rejects_non_3d_volumes(tmp_path):
    # A 4D fMRI/DWI file (or a 2D slice) used to load silently and then
    # fail deep inside SimpleITK with a cryptic error. This pipeline is
    # 3D T1w only — the loader must say so up front.
    vol4d = save_nifti(np.zeros((10, 10, 10, 5), dtype=np.float32),
                       np.eye(4), tmp_path / "fmri.nii.gz")
    with pytest.raises(ValueError, match="expected a 3D volume"):
        load_nifti(vol4d)
    vol2d = save_nifti(np.zeros((10, 10), dtype=np.float32),
                       np.eye(4), tmp_path / "slice.nii.gz")
    with pytest.raises(ValueError, match="expected a 3D volume"):
        load_nifti(vol2d)
