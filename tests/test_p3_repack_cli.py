"""Check that the recovery notebook's arguments reach the actual repack entry point."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


class RepackCliTest(unittest.TestCase):
    def test_notebook_flags_reach_saved_prediction_inventory(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            result = subprocess.run([
                sys.executable, "-m", "scripts.repack_p3_delivery",
                "--data", str(root / "inputs.tar"), "--data-sha256", "a" * 64,
                "--work", str(root / "drive"), "--output", str(root / "output"),
                "--training-commit", "b" * 40, "--export-commit", "c" * 40,
                "--packaging-commit", "d" * 40,
            ], cwd=repo, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("FileNotFoundError: Drive is missing", result.stderr)
        self.assertNotIn("unexpected keyword argument", result.stderr)


if __name__ == "__main__":
    unittest.main()
