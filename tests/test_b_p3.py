import numpy as np
import pytest

from src.eval.metrics import gradient
from src.eval.validation import edge_scores, sharpness_at
from src.eval.validation_seg import images_for_case, segmentation_metrics
from src.fusion.fuse import fuse


def test_sharpness_scan_uses_identical_voxel_neighborhoods():
    shape = (13, 13, 13)
    rng = np.random.default_rng(1)
    x, mu, sharp, b, variance = [rng.random(shape, dtype=np.float32) for _ in range(5)]
    brain = np.ones(shape, dtype=bool)
    edge = (x > 0.8) & (x < 0.9)
    features = edge_scores(
        x, edge, {"C": mu, "S_w1": sharp, "b": b, "mc_var": variance}
    )
    for method in ("G-b", "G-mc", "G-dis", "Global"):
        pred = fuse(method, mu, sharp, brain, tau=0.3, alpha=0.3, b=b, mc_var=variance)
        actual = gradient(pred)[edge].mean() / gradient(x)[edge].mean()
        assert sharpness_at(method, 0.3, features) == pytest.approx(actual)


def test_segmentation_metrics_use_millimeter_surfaces():
    reference = np.zeros((17, 17, 17), dtype=bool)
    reference[3:7, 3:7, 3:7] = True
    pred = np.roll(reference, 2, axis=0)
    assert segmentation_metrics(reference, reference) == (1.0, 0.0)
    assert segmentation_metrics(pred, reference) == (0.5, 2.0)
    assert segmentation_metrics(reference & False, reference) == (0.0, np.inf)


def test_segmentation_fusion_preserves_shuffled_gate_with_empty_tails(tmp_path):
    rng = np.random.default_rng(1)
    shape = (9, 6, 7)
    brain = np.zeros(shape, dtype=np.uint8)
    brain[3:6, 1:5, 1:6] = 1
    mu, sharp, b = [rng.random(shape, dtype=np.float32) for _ in range(3)]
    for run, arrays in (("C_t2_s42", {"mu": mu, "b": b}), ("S_t2_w1_s42", {"x": sharp})):
        directory = tmp_path / run / "val"
        directory.mkdir(parents=True)
        np.savez(directory / "BRATS_001.npz", **arrays)
    scope = slice(2, 7)
    settings = {"G-rand": {"tau": 0.3, "seed": 0}}
    [(name, image)] = images_for_case(
        {"brain": brain}, tmp_path, "BRATS_001", ["G-rand"], settings, scope
    )
    expected = fuse("G-rand", mu, sharp, brain, tau=0.3, b=b, seed=0)
    assert name == "G-rand"
    np.testing.assert_array_equal(image, expected[scope])
