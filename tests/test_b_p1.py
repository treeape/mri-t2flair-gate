import numpy as np
import pytest
from scipy import ndimage as ndi

from src.eval.hallucination import ball, fh_components, lesion_endpoints, regions
from src.eval.metrics import evaluate, masked_ssim
from src.eval.run_eval import pooled_threshold
from src.fusion.fuse import fuse


def test_constant_error_and_ssim():
    brain = np.ones((15, 15, 15), bool)
    label = np.zeros(brain.shape, np.uint8)
    label[6:9, 6:9, 6:9] = 2
    x = np.full(brain.shape, 0.25, np.float32)
    p = x.copy() + 0.25
    m, _ = evaluate(x, p, brain, label, threshold=0.8)
    assert m["MAE"] == m["MAE_lesion"] == 0.25
    assert m["PSNR"] == pytest.approx(10 * np.log10(16))
    assert m["SSIM"] == pytest.approx(
        (2 * 0.25 * 0.5 + 0.0001) / (0.25**2 + 0.5**2 + 0.0001)
    )
    assert m["CR_err"] == 0 and np.isnan(m["Sh_edge"])
    brain[:5] = False
    p = x.copy()
    p[:5] = 19
    assert masked_ssim(x, p, brain) == pytest.approx(1)


def test_measured_contrast_and_gradient_ratios():
    z, x, y = np.indices((21, 21, 21))
    real = (0.1 + 0.01 * z + 0.005 * x).astype(np.float32)
    lesion = (x >= 8) & (x <= 12) & (y >= 8) & (y <= 12) & (z >= 8) & (z <= 12)
    brain = np.ones(real.shape, bool)
    m, _ = evaluate(real, real * 0.5, brain, lesion, threshold=0.8)
    assert m["CR_err"] == pytest.approx(0, abs=1e-6)
    assert m["Sh_edge"] == pytest.approx(0.5)
    assert m["Sh_brain"] == pytest.approx(0.5)
    p = real.copy()
    p[lesion] *= 1.5
    m, _ = evaluate(real, p, brain, lesion, threshold=0.8)
    assert m["CR_err"] == pytest.approx(0.5, abs=1e-6)
    m, _ = evaluate(real, real, brain, lesion, threshold=0.8)
    assert np.isposinf(m["PSNR"]) and m["SSIM"] == pytest.approx(1, abs=1e-5)


def test_false_high_volume_rim_and_lesion_misses():
    x = np.zeros((25, 25, 25), np.float32)
    lesion = np.zeros_like(x, bool)
    lesion[10:12, 10:12, 10:15] = True
    x[lesion] = 0.9
    pred = x.copy()
    pred[10:12, 10:12, 10:14] = 0.2  # 16 of 20 lesion voxels missed
    pred[3:5, 3:5, 3:8] = 0.9  # 20 interior false positives
    pred[0, 5:7, 5:10] = 0.9  # 10 on the rim
    pred[18, 18:20, 18:20] = 0.9  # 4 below minimum
    pred[12:14, 10:12, 10:15] = 0.9  # inside the 3-mm lesion exclusion
    values, fh = lesion_endpoints(
        x, pred, lesion, regions(np.ones_like(x, bool), lesion), 0.5, 0.1, 10
    )
    assert values == dict(FH_vol=20, FH_count=1, FH_vol_rim=10, LMF=0.8, LCM=1)
    assert fh.sum() == 20
    pred = x.copy()
    pred[10, :, :] = 0
    v, _ = lesion_endpoints(
        x, pred, lesion, regions(np.ones_like(x, bool), lesion), 0.5, 0.1, 10
    )
    assert v["LMF"] == 0.5 and v["LCM"] == 0


def test_diagonal_clusters_and_empty_denominator():
    a = np.zeros((15, 15, 15), bool)
    i = np.arange(10)
    a[i, i, i] = 1
    assert fh_components(a, 10)[:2] == (10, 1)
    m, _ = evaluate(
        np.zeros_like(a, float),
        np.zeros_like(a, float),
        np.ones_like(a),
        a & False,
        threshold=0.3,
    )
    assert m["FH_vol"] == 0 and np.isnan(m["LMF"]) and np.isnan(m["LCM"])


def test_exact_pooled_percentile_matches_concatenation(monkeypatch):
    a = np.arange(13**3).reshape((13,) * 3)
    brain = np.ones(a.shape, np.uint8)
    label = np.zeros_like(brain)
    subject = {
        k: {
            "brain": brain,
            "label": label,
            "flair": (a / a.max() * scale).astype(np.float16),
        }
        for k, scale in (("first", 0.9), ("second", 0.62))
    }
    monkeypatch.setattr("src.eval.run_eval.read_case", lambda p, k, keys: subject[k])
    inside = ndi.binary_erosion(brain, structure=ball(2))
    pooled = np.concatenate(
        [v["flair"][inside].astype(float) for v in subject.values()]
    )
    result, n = pooled_threshold(None, list(subject), 99)
    assert n == len(pooled) and result == pytest.approx(np.percentile(pooled, 99))


def test_fusion_limits_spatial_controls_and_dni():
    shape = (2, 2, 2)
    mu = np.zeros(shape, np.float32)
    sharp = np.ones_like(mu)
    brain = np.ones(shape, bool)
    brain.flat[0] = False
    signal = (np.arange(8, dtype=np.float32).reshape(shape) + 1) / 8
    expected = np.where(brain, np.exp(-signal), 0)
    np.testing.assert_array_equal(fuse("G-b", mu, sharp, brain, b=signal, tau=1e-8), mu)
    np.testing.assert_array_equal(
        fuse("G-b", mu, sharp, brain, b=signal, tau=np.inf), brain
    )
    for method, kw in [("G-b", {"b": signal}), ("G-mc", {"mc_var": signal**2})]:
        np.testing.assert_allclose(
            fuse(method, mu, sharp, brain, tau=1, **kw), expected
        )
    rand = fuse("G-rand", mu, sharp, brain, tau=1, b=signal)
    np.testing.assert_array_equal(np.sort(rand[brain]), np.sort(expected[brain]))
    assert not np.array_equal(rand, expected) and rand.flat[0] == 0
    np.testing.assert_array_equal(
        rand, fuse("G-rand", mu, sharp, brain, tau=1, b=signal)
    )
    np.testing.assert_allclose(
        fuse("G-dis", mu, sharp, brain, tau=1)[brain], np.exp(-1)
    )
    np.testing.assert_allclose(fuse("Global", mu, sharp, brain, alpha=0.3), 0.3 * brain)
    np.testing.assert_allclose(
        fuse("DNI", mu, sharp, brain, dni=signal), np.where(brain, signal, 0)
    )
