"""Run the P1 two-case masked-L1 overfit check on CPU."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
import torch
from torch.utils.data import DataLoader

from src.data.dataset import SliceDataset, split_cases
from src.models.unet import UNet

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def masked_l1(mean: torch.Tensor, target: torch.Tensor, brain: torch.Tensor) -> torch.Tensor:
    return ((mean.float() - target.float()).abs() * brain).sum() / brain.sum()


@torch.inference_mode()
def _probe(model: UNet, inputs: torch.Tensor, target: torch.Tensor, brain: torch.Tensor):
    model.eval()
    mean = model(inputs)[:, :1] * brain
    return mean, masked_l1(mean, target, brain).item()


def _save_figures(
    out_dir: Path,
    losses: list[float],
    case_ids: tuple[str, ...],
    inputs: torch.Tensor,
    target: torch.Tensor,
    mean: torch.Tensor,
) -> None:
    figure, axis = plt.subplots(figsize=(7, 4), constrained_layout=True)
    axis.plot(range(1, len(losses) + 1), losses, color="#285c7c")
    axis.set(xlabel="Training step", ylabel="Brain-masked L1")
    figure.savefig(out_dir / "loss_curve.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(len(case_ids), 3, figsize=(9, 6), constrained_layout=True)
    for row, case_id in enumerate(case_ids):
        images = (inputs[row, 1], target[row, 0], mean[row, 0])
        titles = (f"{case_id} T2w", "Target FLAIR", "Predicted FLAIR")
        for axis, image, title in zip(axes[row], images, titles):
            axis.imshow(image.numpy().T, cmap="gray", vmin=0, vmax=1, origin="lower")
            axis.set_title(title)
            axis.set_axis_off()
    figure.savefig(out_dir / "comparison.png", dpi=150)
    plt.close(figure)


def run_overfit(
    proc_root: Path,
    cache_root: Path,
    split_file: Path,
    out_dir: Path,
    steps: int = 300,
    batch_size: int = 1,
) -> dict:
    if steps < 1 or batch_size < 1:
        raise ValueError("Steps and batch size must be positive")
    case_ids = split_cases(split_file, "pilot_train")[:2]
    if len(case_ids) != 2:
        raise ValueError("The P1 overfit check needs two pilot_train cases")
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    dataset = SliceDataset(proc_root, case_ids, cache_root)
    probe_indices = []
    for case_id in case_ids:
        candidates = [index for index, (owner, _) in enumerate(dataset.index) if owner == case_id]
        if not candidates:
            raise ValueError(f"{case_id}: no slices have at least 5% brain coverage")
        probe_indices.append(candidates[len(candidates) // 2])
    inputs, target, brain = (torch.stack(group) for group in zip(*(dataset[i] for i in probe_indices)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = UNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    _, initial_mae = _probe(model, inputs, target, brain)

    model.train()
    losses = []
    while len(losses) < steps:
        for batch, reference, mask in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = masked_l1(model(batch)[:, :1], reference, mask)
            value = loss.item()
            if not math.isfinite(value):
                raise RuntimeError(f"Non-finite training loss at step {len(losses) + 1}")
            loss.backward()
            optimizer.step()
            losses.append(value)
            if len(losses) == steps:
                break
    mean, final_mae = _probe(model, inputs, target, brain)

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "train_loss.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "masked_l1"))
        writer.writerows(enumerate(losses, 1))
    _save_figures(out_dir, losses, case_ids, inputs, target, mean)
    metrics = {
        "case_ids": list(case_ids),
        "steps": steps,
        "batch_size": batch_size,
        "seed": 42,
        "probe_z": [dataset.index[index][1] for index in probe_indices],
        "initial_probe_mae": initial_mae,
        "final_probe_mae": final_mae,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proc_root", type=Path, required=True)
    parser.add_argument("--cache_root", type=Path, default=Path("data/cache/p1"))
    parser.add_argument("--split_json", dest="split_file", type=Path, default=Path("data/split.json"))
    parser.add_argument("--out_dir", type=Path, default=Path("results/pilot/overfit"))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=1)
    args = parser.parse_args()
    try:
        result = run_overfit(**vars(args))
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
