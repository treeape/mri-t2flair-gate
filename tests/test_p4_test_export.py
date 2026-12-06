"""Exercise the G3 gate using a disposable Git repository and synthetic inputs."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.infer.export_preds import export_predictions
from tests.test_p1_interfaces import ConstantModel


class FrozenTestExport(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run_id = "DNI_t2_w1_a0.7364104020"
        self.ckpt = self.root / "blend.pt"
        torch.save({"model": ConstantModel(3).state_dict(), "epoch": 8}, self.ckpt)
        self.cases = [f"BRATS_{i:03}" for i in range(1, 74)]
        self.split = self.root / "data/split.json"
        self.config = self.root / "configs/eval_frozen.yaml"
        for path in (self.split, self.config):
            path.parent.mkdir()
        split_bytes = json.dumps({"version": "v1.0", "test": self.cases}).encode()
        self.split.write_bytes(split_bytes)
        self.config.write_text(json.dumps({
            "g3_status": "frozen", "frozen_on": "2020-01-01",
            "split_sha256": sha256(split_bytes).hexdigest(),
            "test_ids_sha256": sha256(",".join(self.cases).encode()).hexdigest(),
            "checkpoint_sha256": {self.run_id: sha256(self.ckpt.read_bytes()).hexdigest()},
            "reference_runs": {"C": "C_t2_s42"}, "fusion": {"DNI": {"run_id": self.run_id}},
        }), encoding="utf-8")
        self.git("init", "-q")
        self.git("add", "configs", "data")
        self.git("commit", "-qm", "freeze fixture")
        repo = patch("src.infer.export_preds.REPO_ROOT", self.root)
        repo.start()
        self.addCleanup(repo.stop)

    def git(self, *args):
        return subprocess.check_output([
            "git", "-c", "user.name=Test", "-c", "user.email=test@example.org", "-c", "commit.gpgsign=false", *args,
        ], cwd=self.root, env={**os.environ, "GIT_AUTHOR_DATE": "2020-01-01T00:00:00Z",
                               "GIT_COMMITTER_DATE": "2020-01-01T00:00:00Z"})

    def export(self, **changes):
        args = dict(run_id=self.run_id, split="test", keys=("x",), proc_root=self.root / "proc",
                    pred_root=self.root / "preds", split_file=self.split, ckpt=self.ckpt, config=self.config)
        return export_predictions(**{**args, **changes})

    def test_refuses_test_inputs_without_a_freeze(self):
        with patch("src.infer.export_preds.read_case") as read_case:
            with self.assertRaisesRegex(ValueError, "annotated g3-freeze"):
                self.export()
            read_case.assert_not_called()

    def test_requires_exact_configuration_and_weight(self):
        self.git("tag", "-a", "g3-freeze", "-m", "freeze fixture")
        alternate = self.root / "changed.yaml"
        alternate.write_bytes(self.config.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "exact configuration"):
            self.export(config=alternate)
        bad_ckpt = self.root / "different.pt"
        bad_ckpt.write_bytes(b"different checkpoint")
        with self.assertRaisesRegex(ValueError, "checkpoint SHA-256"):
            self.export(ckpt=bad_ckpt)

    def test_stamps_frozen_test_export_and_preserves_completed_run(self):
        self.git("tag", "-a", "g3-freeze", "-m", "freeze fixture")
        image = np.ones((2, 3, 3), dtype=np.float16)
        brain = np.ones_like(image, dtype=np.uint8)
        brain[:, 0] = 0
        with patch("src.infer.export_preds.UNet", ConstantModel), \
             patch("src.infer.export_preds._predict", return_value={"x": image}) as predict, \
             patch("src.infer.export_preds.read_case", return_value={"t2": image, "brain": brain}):
            path = self.export()
            self.assertEqual(self.export(), path)
            self.assertEqual(predict.call_count, len(self.cases))
        self.assertEqual({file.stem for file in path.glob("*.npz")}, set(self.cases))
        meta = json.loads((path.parent / "run_meta.json").read_bytes())
        self.assertEqual(meta["g3_freeze_commit"], self.git("rev-parse", "g3-freeze^{commit}").decode().strip())
        self.assertEqual(meta["splits_exported"], ["test"])
        self.assertGreater(meta["created_at"], meta["g3_freeze_time"])
        with np.load(path / f"{self.cases[0]}.npz", allow_pickle=False) as output:
            np.testing.assert_array_equal(output["x"], image * brain)


if __name__ == "__main__":
    unittest.main()
