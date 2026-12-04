import numpy as np
import pandas as pd
import pytest

from src.eval.hallucination import fh_components, regions
from src.eval.metrics import gradient
from src.eval.pilot import ause_curve, blend_at, scan_case
from src.eval.pilot_report import crossing


def test_sparsification_averages_tied_voxels():
    error = np.array([3.0, 1.0, 5.0, 7.0])
    retained = np.array([1, 2, 3, 4])
    np.testing.assert_allclose(
        ause_curve(error, np.array([1.0, 1.0, 2.0, 2.0]), retained),
        [2, 2, 10 / 3, 4],
    )
    np.testing.assert_allclose(ause_curve(error, error, retained), [1, 2, 3, 4])


def test_scan_matches_full_volume_metrics(monkeypatch):
    shape = (23, 23, 23)
    brain = np.ones(shape, dtype=bool)
    lesion = np.zeros(shape, dtype=bool)
    lesion[13:16, 13:16, 13:16] = True
    x = (0.2 + 0.01 * np.indices(shape)[0]).astype(np.float32)
    c, s = x.copy(), x.copy() * 1.1
    c[4:7, 4:7, 4:7] = 0.8
    s[4:7, 4:7, 4:7] = 0.95
    volumes = {
        "C": c,
        "S_w1": s,
        "b": np.full(shape, 0.02, np.float32),
        "mc_var": np.full(shape, 0.04, np.float32),
    }
    params = {"Global": [0.5], "G-b": [0.1], "G-dis": [0.2], "G-mc": [0.1]}
    monkeypatch.setattr("src.eval.pilot.GRIDS", params)
    masks = regions(brain, lesion)
    thresholds = {"pilot_val": 0.85, "val": 0.92}
    for row in scan_case("case", x, volumes, masks, thresholds):
        pred = blend_at(row["method"], row["parameter"], volumes, brain)
        t = thresholds[row["threshold"]]
        candidate = masks["out"] & (pred > t) & (x <= t) & (pred - x >= 0.1)
        assert row["FH_vol"] == fh_components(candidate, 10)[0]
        assert row["Sh_edge"] == pytest.approx(
            gradient(pred)[masks["edge"]].mean() / gradient(x)[masks["edge"]].mean()
        )


def test_matching_takes_first_crossing_in_parameter_order():
    grid = pd.DataFrame({"parameter": [0.0, 1.0, 2.0, 3.0], "R": [0.0, 0.8, 0.6, 1.0]})
    param, count = crossing(grid)
    assert count == 3
    assert param == pytest.approx(0.875)
