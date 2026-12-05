"""Train the P3 FLAIR segmentation model with foreground Dice and BCE."""

import math
from pathlib import Path
from pickle import UnpicklingError
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.data.dataset import SliceDataset
from src.infer.seg_infer import predict_mask
from src.models.unet import UNet
from src.train.p2_pilot import batch_inputs, recover_selection, save_checkpoint, write_history


def load_seg_checkpoint(path: Path) -> dict:
    """Read SEG state, including Dice scalars recorded by earlier NumPy versions."""
    scalar_paths = ("numpy._core.multiarray.scalar", "numpy.core.multiarray.scalar")
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except UnpicklingError as error:
        if not any(f"GLOBAL {name} " in str(error) for name in scalar_paths):
            raise
    # NumPy 1.x and 2.x pickle the same scalar constructor under different paths.
    scalar_constructor = np.float64(0).__reduce__()[0]
    allowlist = [(scalar_constructor, name) for name in scalar_paths]
    with torch.serialization.safe_globals([*allowlist, np.dtype, type(np.dtype(np.float64))]):
        return torch.load(path, map_location="cpu", weights_only=True)


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor, brain: torch.Tensor) -> torch.Tensor:
    logits = logits.float()
    truth = target * brain
    probabilities = logits.sigmoid() * brain
    overlap = (probabilities * truth).sum()
    dice = (2 * overlap + 1) / (probabilities.sum() + truth.sum() + 1)
    bce = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    return 1 - dice + (bce * brain).sum() / brain.sum().clamp_min(1)


def case_dice(
    model: UNet, case: dict, device: torch.device, batch_size: int, amp_dtype: torch.dtype | None,
) -> float:
    brain = case["brain"].astype(bool)
    pred = predict_mask(model, case["flair"], brain, device, batch_size, amp_dtype).astype(bool)
    truth = case["label"] > 0
    size = int(np.count_nonzero(pred)) + int(np.count_nonzero(truth))
    return 2 * int(np.count_nonzero(pred & truth)) / size if size else 1.0


def fit_seg(
    dataset: SliceDataset,
    validation: list[dict],
    config: dict,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    directory: Path,
    workers: int,
    cu_per_hour: float,
    signature: dict,
) -> tuple[Path, list[dict]]:
    directory.mkdir(parents=True, exist_ok=True)
    latest, best, pending = (directory / name for name in ("latest.pt", "best.pt", "best.pending.pt"))
    previous = load_seg_checkpoint(latest) if latest.exists() else {}
    if previous and previous["signature"] != signature:
        raise ValueError(f"{latest}: configuration, code or input data changed")
    history = previous.get("history", [])
    best_epoch = previous.get("selected_epoch")
    recover_selection(best, best_epoch)
    total = config["seg_epochs"]
    if len(history) == total:
        if not best.is_file():
            raise RuntimeError(f"{best}: selected weights missing for the completed SEG run")
        write_history(directory / "epochs.csv", history)
        return best, history

    torch.manual_seed(config["seed"])
    model = UNet(out_channels=1).to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["seg_lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    if previous:
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        scheduler.load_state_dict(previous["scheduler"])
        if previous["scaler"] and scaler.is_enabled():
            scaler.load_state_dict(previous["scaler"])
    del previous
    best_dice = max((row["val_monitor_dice"] for row in history), default=-math.inf)
    for epoch in range(len(history) + 1, total + 1):
        seed = config["seed"] + epoch - 1
        torch.manual_seed(seed)
        loader = DataLoader(
            dataset, batch_size=config["batch_size"], shuffle=True,
            generator=torch.Generator().manual_seed(seed), num_workers=workers,
            pin_memory=device.type == "cuda", prefetch_factor=1 if workers else None,
        )
        model.train()
        start = perf_counter()
        sum_loss = torch.zeros((), device=device)
        for slices, target, brain in loader:
            inputs = batch_inputs(slices, device)
            target = target.to(device, non_blocking=True)
            brain = brain.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(inputs)
            loss = segmentation_loss(logits, target, brain)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            sum_loss += loss.detach() * len(slices)
        train_loss = sum_loss.item() / len(dataset)
        if not math.isfinite(train_loss):
            raise RuntimeError(f"Non-finite SEG training loss at epoch {epoch}")
        train_seconds = perf_counter() - start
        dice = mean(case_dice(model, case, device, config["batch_size"], amp_dtype) for case in validation)
        seconds = perf_counter() - start
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        history.append({
            "epoch": epoch,
            "loss": train_loss,
            "val_monitor_dice": dice,
            "lr": lr,
            "train_slices": len(dataset),
            "train_seconds": train_seconds,
            "epoch_seconds": seconds,
            "train_slices_per_second": len(dataset) / train_seconds,
            "cu_estimate": seconds / 3600 * cu_per_hour,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type.upper(),
            "precision": str(amp_dtype or torch.float32),
        })
        weights = {"model": model.state_dict(), "epoch": epoch}
        is_best = dice > best_dice
        if is_best:
            best_epoch, best_dice = epoch, dice
            save_checkpoint(weights, pending)
        save_checkpoint({
            **weights, "signature": signature, "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "history": history, "selected_epoch": best_epoch,
        }, latest)
        if is_best:
            pending.replace(best)
        write_history(directory / "epochs.csv", history)
        print(f"SEG {epoch}/{total} Dice+BCE={train_loss:.5f} val_monitor_Dice={dice:.5f} "
              f"{len(dataset) / train_seconds:.1f} slices/s", flush=True)
    return best, history
