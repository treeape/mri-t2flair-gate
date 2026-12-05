"""Export the selected DNI weight interpolation on the 73 validation subjects."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml

from src.data.dataset import split_cases
from src.eval.pilot import digest
from src.infer.dni import interpolate
from src.infer.export_preds import export_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c", type=Path, required=True)
    parser.add_argument("--s", type=Path, required=True)
    parser.add_argument("--pred-root", type=Path, required=True)
    parser.add_argument("--proc", type=Path, default=Path("proc"))
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/eval_frozen.yaml"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_bytes())
    cases = split_cases(args.split, "val")
    if len(cases) != 73 or digest(args.split) != cfg["split_sha256"]:
        raise ValueError("DNI export requires the fixed validation cohort")
    alpha = cfg["fusion"]["DNI"]["alpha"]
    endpoints = {"c_sha256": digest(args.c), "s_w1_sha256": digest(args.s)}
    hashes = cfg["checkpoint_sha256"]
    if endpoints != {
        "c_sha256": hashes["C_t2_s42"],
        "s_w1_sha256": hashes["S_t2_w1_s42"],
    }:
        raise ValueError("DNI endpoint hashes do not match the formal C and S_w1")
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    c = torch.load(args.c, map_location="cpu", weights_only=True)
    s = torch.load(args.s, map_location="cpu", weights_only=True)
    run = f"DNI_t2_w1_a{alpha:.10f}"
    root = args.pred_root / run
    if root.exists():
        raise FileExistsError(f"{root}: choose a fresh prediction directory")
    args.pred_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="matched-dni-", dir=args.pred_root) as directory:
        work = Path(directory)
        checkpoint = work / "blend.pt"
        torch.save(
            {
                "model": interpolate(c["model"], s["model"], alpha),
                "epoch": s["epoch"],
                "endpoints": endpoints,
                "alpha": alpha,
            },
            checkpoint,
        )
        exported = export_predictions(
            run_id=run,
            split="val",
            keys=("x",),
            proc_root=args.proc,
            pred_root=work,
            split_file=args.split,
            ckpt=checkpoint,
            config=args.config,
            device_name=args.device,
            batch_size=args.batch_size,
            amp_dtype=torch.float16 if args.device == "cuda" else None,
        )
        candidates = {file.stem: file for file in exported.glob("*.npz")}
        if set(candidates) != set(cases):
            raise ValueError("DNI case inventory differs from the validation split")
        metadata_path = exported.parent / "run_meta.json"
        metadata = json.loads(metadata_path.read_bytes())
        metadata.update(alpha=alpha, endpoints=endpoints, ckpt_path="blend.pt")
        metadata_path.write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        checkpoint.replace(exported.parent / "blend.pt")
        verification = {
            case: {"sha256": digest(path), "bytes": path.stat().st_size}
            for case, path in sorted(candidates.items())
        }
        (exported.parent / "verification.json").write_text(
            json.dumps(verification, indent=2) + "\n", encoding="utf-8"
        )
        exported.parent.rename(root)
    print(
        f"{run}: {len(cases)} verified validation predictions at alpha={alpha:.12f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
