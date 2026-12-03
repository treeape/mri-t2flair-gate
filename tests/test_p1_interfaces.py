"""Exercise the P1 interfaces using synthetic proc_v1 volumes."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from src.data.dataset import SliceDataset, VOLUME_SHAPE
from src.infer.export_preds import export_predictions
from src.models.patchgan import PatchGAN
from src.models.unet import UNet


class ConstantModel(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.values = nn.Parameter(torch.tensor([0.25, -8.0]))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.values.view(1, 2, 1, 1).expand(inputs.shape[0], 2, *inputs.shape[2:])


class P1InterfacesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        temporary = TemporaryDirectory(prefix="p1-interfaces-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.proc = cls.root / "proc"
        cls.proc.mkdir()
        cls.cache = cls.root / "cache"
        z, x, y = np.ogrid[:155, :240, :240]
        cls.t2 = (z / 200 + x / 10000 + y / 20000).astype(np.float16)
        cls.t1 = (1 - cls.t2).astype(np.float16)
        cls.flair = (cls.t2 * 0.55).astype(np.float16)
        cls.brain = np.zeros(VOLUME_SHAPE, dtype=np.uint8)
        cls.brain[0, :12] = 1
        cls.brain[1, :12] = 1
        cls.brain[1, 0, 0] = 0  # One voxel below the 5% threshold.
        cls.brain[19, :30, 40:160] = 1
        cls.brain[-1, 1:13] = 1
        first = cls.proc / "BRATS_001.npz"
        np.savez_compressed(
            first, t2=cls.t2, t1=cls.t1, flair=cls.flair, brain=cls.brain,
            label=np.zeros(VOLUME_SHAPE, dtype=np.uint8),
        )
        for case_id in ("BRATS_002", "BRATS_003"):
            shutil.copyfile(first, cls.proc / f"{case_id}.npz")
        cls.split_file = cls.root / "split.json"
        cls.split_file.write_text(json.dumps({
            "version": "v1.0",
            "seed": 42,
            "pilot_train": ["BRATS_001", "BRATS_002"],
            "pilot_val": ["BRATS_001", "BRATS_002", "BRATS_003", "BRATS_004"],
            "val": ["BRATS_002"],
        }))
        torch.set_num_threads(min(4, torch.get_num_threads()))

    def test_dataset_coverage_channels_and_edges(self) -> None:
        dataset = SliceDataset(self.proc, ["BRATS_001"], self.cache, modalities="t2t1")
        self.assertEqual(dataset.index, [("BRATS_001", z) for z in (0, 19, 154)])
        for index, z, neighbors in ((0, 0, [0, 0, 1]), (-1, 154, [153, 154, 154])):
            inputs, target, brain = dataset[index]
            self.assertEqual((inputs.shape, target.shape, brain.shape), (
                (6, 240, 240), (1, 240, 240), (1, 240, 240),
            ))
            self.assertEqual((inputs.dtype, target.dtype, brain.dtype), (
                torch.float32, torch.float32, torch.uint8,
            ))
            np.testing.assert_array_equal(inputs.numpy()[:3], self.t2[neighbors])
            np.testing.assert_array_equal(inputs.numpy()[3:], self.t1[neighbors])
            np.testing.assert_array_equal(target.numpy()[0], self.flair[z])
            np.testing.assert_array_equal(brain.numpy()[0], self.brain[z])
        t2_only = SliceDataset(self.proc, ["BRATS_001"], self.cache)
        self.assertEqual(t2_only[0][0].shape, (3, 240, 240))
        cached = t2_only.case_paths["BRATS_001"] / "t2.npy"
        self.assertIsInstance(np.load(cached, mmap_mode="r", allow_pickle=False), np.memmap)

    def test_left_right_flip_is_synchronized(self) -> None:
        dataset = SliceDataset(self.proc, ["BRATS_001"], self.cache, augment=True)
        with patch("src.data.dataset.torch.rand", return_value=torch.tensor(0.75)):
            original = dataset[1]
        with patch("src.data.dataset.torch.rand", return_value=torch.tensor(0.25)):
            flipped = dataset[1]
        for before, after in zip(original, flipped):
            torch.testing.assert_close(after, before.flip((-2,)))

    def test_model_geometry(self) -> None:
        inputs = torch.zeros((1, 3, 240, 240))
        unet, discriminator = UNet().eval(), PatchGAN().eval()
        with torch.inference_mode():
            output = unet(inputs)
            patches = discriminator(inputs, output[:, :1])
        self.assertEqual(output.shape, (1, 2, 240, 240))
        self.assertEqual(patches.shape, (1, 1, 28, 28))
        receptive_field = stride = 1
        for layer in discriminator.features:
            if isinstance(layer, nn.Conv2d):
                receptive_field += (layer.kernel_size[0] - 1) * stride
                stride *= layer.stride[0]
        self.assertEqual(receptive_field, 70)

    def test_identity_export_via_cli(self) -> None:
        pred_root = self.root / "identity"
        subprocess.run([
            sys.executable, "-m", "src.infer.export_preds",
            "--run_id", "DUMMY_identity", "--split", "pilot_val", "--keys", "x",
            "--proc_root", str(self.proc), "--pred_root", str(pred_root),
            "--split_json", str(self.split_file),
        ], check=True, capture_output=True, text=True)
        run = pred_root / "DUMMY_identity"
        files = sorted((run / "pilot_val").glob("*.npz"))
        self.assertEqual([file.stem for file in files], ["BRATS_001", "BRATS_002", "BRATS_003"])
        with np.load(files[0], allow_pickle=False) as archive:
            self.assertEqual(archive.files, ["x"])
            self.assertEqual(archive["x"].dtype, np.float16)
            np.testing.assert_array_equal(archive["x"], self.t2 * self.brain)
        meta = json.loads((run / "run_meta.json").read_text())
        self.assertEqual(set(meta), {
            "run_id", "contract_version", "git_commit", "config", "ckpt_path", "ckpt_sha256",
            "epoch", "seed", "gpu", "wall_time_h", "cu_used", "splits_exported", "created_at",
        })
        self.assertEqual(meta["splits_exported"], ["pilot_val"])
        self.assertEqual(meta["ckpt_sha256"], "")
        self.assertEqual(meta["cu_used"], 0.0)

    def test_prediction_keys_and_weight_provenance(self) -> None:
        ckpt = self.root / "weights.pt"
        torch.save({"model": ConstantModel(3).state_dict(), "epoch": 3}, ckpt)
        with patch("src.infer.export_preds.UNet", ConstantModel):
            destination = export_predictions(
                run_id="C_smoke", split="val", keys=("mu", "b"),
                proc_root=self.proc, pred_root=self.root / "learned",
                split_file=self.split_file, ckpt=ckpt,
            )
        with np.load(destination / "BRATS_002.npz", allow_pickle=False) as archive:
            self.assertEqual(archive["mu"].dtype, np.float16)
            np.testing.assert_array_equal(archive["mu"], np.float16(0.25) * self.brain)
            np.testing.assert_array_equal(archive["b"], np.float16(np.exp(-7)) * self.brain)
        meta = json.loads((destination.parent / "run_meta.json").read_text())
        self.assertEqual(meta["ckpt_sha256"], hashlib.sha256(ckpt.read_bytes()).hexdigest())
        self.assertEqual(meta["epoch"], 3)

    def test_overfit_cli_creates_diagnostics(self) -> None:
        out_dir = self.root / "overfit"
        env = {**os.environ, "MPLCONFIGDIR": str(self.root / "matplotlib")}
        subprocess.run([
            sys.executable, "-m", "src.train.p1_overfit",
            "--proc_root", str(self.proc), "--cache_root", str(self.cache),
            "--split_json", str(self.split_file), "--out_dir", str(out_dir), "--steps", "2",
        ], check=True, capture_output=True, text=True, env=env)
        self.assertTrue((out_dir / "loss_curve.png").is_file())
        self.assertTrue((out_dir / "comparison.png").is_file())
        self.assertEqual(len((out_dir / "train_loss.csv").read_text().splitlines()), 3)
        metrics = json.loads((out_dir / "metrics.json").read_text())
        self.assertEqual(metrics["case_ids"], ["BRATS_001", "BRATS_002"])
        self.assertEqual(metrics["steps"], 2)


if __name__ == "__main__":
    unittest.main()
