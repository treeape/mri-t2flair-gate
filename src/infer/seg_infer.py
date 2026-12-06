"""Apply the v1.0 2.5D FLAIR segmenter to a single volume."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import VOLUME_SHAPE, stack_slices
from src.models.unet import UNet


@torch.inference_mode()
def predict_mask(
    model: UNet,
    flair: np.ndarray,
    brain: np.ndarray,
    device: torch.device,
    batch_size: int,
    amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    model.eval()
    mask = np.empty(flair.shape, dtype=np.uint8)
    for first in range(0, flair.shape[0], batch_size):
        last = min(first + batch_size, flair.shape[0])
        slices = torch.from_numpy(stack_slices((flair,), range(first, last))).to(device)
        if device.type == "cuda":
            slices = slices.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(slices)[:, 0].float()
        if not torch.isfinite(logits).all().item():
            raise ValueError("Non-finite SEG logits")
        mask[first:last] = (logits >= 0).cpu().numpy() & brain[first:last].astype(bool)
    return mask


def load_weights(path: Path, device: torch.device) -> UNet:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = UNet(out_channels=1).to(device)
    model.load_state_dict(payload.get("model", payload))
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--input_npz", type=Path, required=True)
    parser.add_argument("--key", choices=("flair", "x", "mu"), required=True)
    parser.add_argument("--brain_npz", type=Path, help="Matching proc_v1 case for the reference brain mask")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with np.load(args.input_npz, allow_pickle=False) as arrays:
        flair = arrays[args.key]
        brain = arrays["brain"] if "brain" in arrays.files else flair != 0
    if args.brain_npz is not None:
        with np.load(args.brain_npz, allow_pickle=False) as arrays:
            brain = arrays["brain"]
    if flair.shape != VOLUME_SHAPE or not np.isfinite(flair).all():
        parser.error(f"Expected a finite FLAIR volume with shape {VOLUME_SHAPE}")
    if brain.shape != VOLUME_SHAPE or not np.isin(brain, (0, 1)).all():
        parser.error(f"Expected a binary brain mask with shape {VOLUME_SHAPE}")
    device = torch.device("cpu")
    model = load_weights(args.ckpt, device)
    mask = predict_mask(model, flair, brain, device, args.batch_size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as stream:
        np.save(stream, mask, allow_pickle=False)
    print(f"Saved a {mask.shape} uint8 segmentation to {args.out}")


if __name__ == "__main__":
    main()
