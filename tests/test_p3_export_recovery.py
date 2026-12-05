"""Regression coverage for P3 SEG checkpoints containing NumPy Dice scores."""

from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.train.p3_production import SEG, completed_weights
from src.train.segmentation import case_dice


class SegmenterCheckpointTest(unittest.TestCase):
    def test_export_reads_legacy_dice_and_checks_provenance(self) -> None:
        signature = {"run_id": SEG, "git_commit": "a" * 40}
        history = [
            {"epoch": 1, "val_monitor_dice": np.float64(0.81)},
            {"epoch": 2, "val_monitor_dice": np.float64(0.80)},
        ]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            last = root / "latest.pt"
            best = root / "best.pt"
            weights = {"weight": torch.ones(1)}
            torch.save({"model": weights, "epoch": 1}, best)
            torch.save({
                "model": weights, "history": history, "signature": signature,
                "selected_epoch": 1,
            }, last)
            with self.assertRaises(UnpicklingError):
                torch.load(last, weights_only=True)
            selected, rows = completed_weights(root, "best.pt", 2, signature)
            self.assertEqual(selected, best)
            self.assertEqual(rows, history)
            with self.assertRaisesRegex(ValueError, "training provenance differs"):
                completed_weights(root, "best.pt", 2, {**signature, "git_commit": "b" * 40})
            with self.assertRaises(UnpicklingError):
                torch.load(last, weights_only=True)

    def test_dice_for_future_checkpoints_is_a_python_float(self) -> None:
        foreground = np.array([[[1, 0]]], dtype=np.uint8)
        reference = {"brain": np.ones_like(foreground), "flair": foreground, "label": foreground}
        count_nonzero = np.count_nonzero
        with (
            patch("src.train.segmentation.predict_mask", return_value=foreground),
            patch("src.train.segmentation.np.count_nonzero", side_effect=lambda x: np.int64(count_nonzero(x))),
        ):
            score = case_dice(None, reference, torch.device("cpu"), 1, None)
        self.assertIs(type(score), float)
        self.assertEqual(score, 1.0)


if __name__ == "__main__":
    unittest.main()
