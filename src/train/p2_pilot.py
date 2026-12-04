"""Train the fixed 40/10 P2 pilot and export the eight pilot_val runs."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import SliceDataset, VOLUME_SHAPE, read_case, split_cases, stack_slices
from src.infer.dni import interpolate
from src.infer.export_preds import _git_commit, export_predictions
from src.models.patchgan import PatchGAN
from src.models.unet import UNet


CONFIG = Path("configs/p2_pilot.json")


def save_checkpoint(payload: dict, path: Path) -> None:
    staged = path.with_suffix(".pt.part")
    torch.save(payload, staged)
    staged.replace(path)


def build_unet(device: torch.device) -> UNet:
    model = UNet().to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    return model


def batch_inputs(slices: torch.Tensor, device: torch.device) -> torch.Tensor:
    slices = slices.to(device, non_blocking=True)
    return slices.contiguous(memory_format=torch.channels_last) if device.type == "cuda" else slices


def configure_device(device: torch.device) -> torch.dtype | None:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if device.type != "cuda":
        return None
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


def train_epoch(
    model: UNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    laplace: bool = False,
    discriminator: PatchGAN | None = None,
    discriminator_optimizer: torch.optim.Optimizer | None = None,
    adv_weight: float = 0,
    l1_weight: int = 100,
) -> dict[str, float]:
    model.train()
    sums = torch.zeros(4, device=device)
    for slices, target, brain in loader:
        inputs = batch_inputs(slices, device)
        target = target.to(device, non_blocking=True)
        brain = brain.to(device, non_blocking=True)
        brain_size = brain.sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            output = model(inputs)
        mean = output[:, :1].float()
        absolute = (mean - target).abs()
        l1 = (absolute * brain).sum() / brain_size
        loss = l1
        if laplace:
            log_b = output[:, 1:2].float().clamp(-7, 2)
            loss = ((absolute * (-log_b).exp() + log_b) * brain).sum() / brain_size

        d_loss = l1.new_zeros(())
        g_adv = l1.new_zeros(())
        if discriminator is not None:
            discriminator_optimizer.zero_grad(set_to_none=True)
            fake = mean * brain
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                real_score = discriminator(inputs, target)
                fake_score = discriminator(inputs, fake.detach())
            d_loss = ((real_score.float() - 1).square().mean() + fake_score.float().square().mean()) / 2
            scaler.scale(d_loss).backward()
            scaler.step(discriminator_optimizer)
            discriminator.requires_grad_(False)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                generator_score = discriminator(inputs, fake)
            g_adv = (generator_score.float() - 1).square().mean()
            loss = l1_weight * l1 + adv_weight * g_adv
            discriminator.requires_grad_(True)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        sums += torch.stack((loss.detach(), l1.detach(), d_loss.detach(), g_adv.detach())) * len(slices)

    values = (sums / len(loader.dataset)).cpu().tolist()
    if not all(map(math.isfinite, values)):
        raise RuntimeError("Non-finite epoch losses")
    keys = ("loss", "brain_l1", "d_loss", "g_adv")
    return dict(zip(keys, values))


@torch.inference_mode()
def validation_mae(
    model: UNet,
    cases: list[dict[str, np.ndarray]],
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> float:
    model.eval()
    case_errors = []
    for case in cases:
        absolute_sum = torch.zeros((), device=device)
        for first in range(0, VOLUME_SHAPE[0], batch_size):
            z = range(first, min(first + batch_size, VOLUME_SHAPE[0]))
            inputs = batch_inputs(torch.from_numpy(stack_slices((case["t2"],), z)), device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                mean = model(inputs)[:, 0]
            target = torch.from_numpy(case["flair"][z.start:z.stop]).to(device)
            brain = torch.from_numpy(case["brain"][z.start:z.stop]).to(device)
            absolute_sum += ((mean.float() - target).abs() * brain).sum()
        case_errors.append(absolute_sum.item() / np.count_nonzero(case["brain"]))
    value = float(np.mean(case_errors))
    if not math.isfinite(value):
        raise RuntimeError("Non-finite validation MAE")
    return value


def write_history(path: Path, history: list[dict]) -> None:
    staged = path.with_suffix(".csv.part")
    with staged.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)
    staged.replace(path)


def recover_selection(selected: Path, selected_epoch: int | None) -> None:
    pending = selected.with_name(f"{selected.stem}.pending.pt")
    if selected_epoch is not None and pending.is_file():
        candidate = torch.load(pending, map_location="cpu", weights_only=True)
        if candidate["epoch"] == selected_epoch:
            pending.replace(selected)


def fit(
    run_id: str,
    kind: str,
    dataset: SliceDataset,
    validation: list[dict[str, np.ndarray]],
    config: dict,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    directory: Path,
    workers: int,
    cu_per_hour: float,
    source_commit: str,
    split_sha256: str,
    *,
    c_best: Path | None = None,
    adv_weight: float = 0,
    validation_split: str = "pilot_val",
    input_sha256: str | None = None,
) -> tuple[Path, list[dict]]:
    directory.mkdir(parents=True, exist_ok=True)
    latest = directory / "latest.pt"
    selected = directory / ("best.pt" if kind == "C" else "last.pt")
    pending = selected.with_name(f"{selected.stem}.pending.pt")
    metric = f"{validation_split}_brain_mae"
    signature = {
        "run_id": run_id,
        "git_commit": source_commit,
        "split_sha256": split_sha256,
        "config": config,
    }
    if input_sha256 is not None:
        signature.update({"input_sha256": input_sha256, "validation_split": validation_split})
        if c_best is not None:
            signature["c_best_sha256"] = hashlib.sha256(c_best.read_bytes()).hexdigest()
    previous = torch.load(latest, map_location="cpu", weights_only=True) if latest.exists() else {}
    if previous and previous["signature"] != signature:
        raise ValueError(f"{latest}: configuration, code, or split changed")
    total_epochs = config["gan_epochs"] if kind == "S" else config["regression_epochs"]
    history = previous.get("history", [])
    selected_epoch = previous.get("selected_epoch")
    recover_selection(selected, selected_epoch)
    if len(history) == total_epochs and selected.is_file():
        write_history(directory / "epochs.csv", history)
        return selected, history

    torch.manual_seed(config["seed"])
    model = build_unet(device)
    discriminator = None
    discriminator_optimizer = None
    scheduler = None
    if kind == "S":
        model.load_state_dict(torch.load(c_best, map_location="cpu", weights_only=True)["model"])
        discriminator = PatchGAN().to(device)
        if device.type == "cuda":
            discriminator.to(memory_format=torch.channels_last)
        betas = tuple(config["gan_betas"])
        optimizer = torch.optim.Adam(model.parameters(), lr=config["gan_generator_lr"], betas=betas)
        discriminator_optimizer = torch.optim.Adam(
            discriminator.parameters(), lr=config["gan_discriminator_lr"], betas=betas
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["regression_lr"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    if previous:
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        if previous["scaler"] and scaler.is_enabled():
            scaler.load_state_dict(previous["scaler"])
        if scheduler is not None:
            scheduler.load_state_dict(previous["scheduler"])
        if discriminator is not None:
            discriminator.load_state_dict(previous["discriminator"])
            discriminator_optimizer.load_state_dict(previous["discriminator_optimizer"])
    del previous

    if len(history) == total_epochs:
        raise RuntimeError(f"{selected}: selected weights missing for a completed run")
    best_mae = min((row[metric] for row in history), default=float("inf"))
    for epoch in range(len(history) + 1, total_epochs + 1):
        epoch_seed = config["seed"] + epoch - 1
        torch.manual_seed(epoch_seed)
        loader = DataLoader(
            dataset,
            batch_size=config["batch_size"],
            shuffle=True,
            generator=torch.Generator().manual_seed(epoch_seed),
            num_workers=workers,
            pin_memory=device.type == "cuda",
            prefetch_factor=1 if workers else None,
        )
        lr = optimizer.param_groups[0]["lr"]
        laplace = kind == "C" and epoch > config["c_warmup_epochs"]
        start = perf_counter()
        losses = train_epoch(
            model, loader, optimizer, scaler, device, amp_dtype,
            laplace=laplace,
            discriminator=discriminator,
            discriminator_optimizer=discriminator_optimizer,
            adv_weight=adv_weight,
            l1_weight=config["gan_l1_weight"],
        )
        train_seconds = perf_counter() - start
        mae = validation_mae(model, validation, config["batch_size"], device, amp_dtype)
        seconds = perf_counter() - start
        if scheduler is not None:
            scheduler.step()
        row = {
            "epoch": epoch,
            "objective": "gan" if kind == "S" else ("laplace_nll" if laplace else "l1"),
            **losses,
            metric: mae,
            "lr": lr,
            "train_slices": len(dataset),
            "train_seconds": train_seconds,
            "epoch_seconds": seconds,
            "train_slices_per_second": len(dataset) / train_seconds,
            "cu_estimate": seconds / 3600 * cu_per_hour,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type.upper(),
            "precision": str(amp_dtype or torch.float32),
        }
        history.append(row)
        weights = {"model": model.state_dict(), "epoch": epoch}
        is_selected = (kind == "C" and mae < best_mae) or (kind != "C" and epoch == total_epochs)
        if is_selected:
            save_checkpoint(weights, pending)
            selected_epoch = epoch
            best_mae = mae
        save_checkpoint({
            **weights,
            "signature": signature,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict(),
            "discriminator": discriminator.state_dict() if discriminator is not None else None,
            "discriminator_optimizer": (
                discriminator_optimizer.state_dict() if discriminator_optimizer is not None else None
            ),
            "history": history,
            "selected_epoch": selected_epoch,
        }, latest)
        if is_selected:
            pending.replace(selected)
        write_history(directory / "epochs.csv", history)
        print(f"{run_id} {epoch}/{total_epochs} {row['objective']}={losses['loss']:.5f} "
              f"val_mae={mae:.5f} {row['train_slices_per_second']:.1f} slices/s", flush=True)
    return selected, history


def run(args: argparse.Namespace) -> None:
    config = json.loads(args.config.read_text())
    source_commit = args.source_commit if args.source_commit else _git_commit()
    split_sha256 = hashlib.sha256(args.split_file.read_bytes()).hexdigest()
    device = torch.device(args.device)
    amp_dtype = configure_device(device)
    train = split_cases(args.split_file, "pilot_train")
    val = split_cases(args.split_file, "pilot_val")
    if len(train) != 40 or len(val) != 10 or set(train) & set(val):
        raise ValueError("Expected 40 pilot_train and 10 disjoint pilot_val cases")
    dataset = SliceDataset(args.proc_root, train, args.cache_root, augment=True)
    if {case for case, _ in dataset.index} != set(train):
        raise ValueError("A pilot_train case has no eligible slices")
    validation = [read_case(args.proc_root, case_id, ("t2", "flair", "brain")) for case_id in val]
    print(f"P2 {device}: {len(dataset)} train slices, {len(val)} validation subjects", flush=True)

    ckpt_root = args.work_root / "ckpt"
    pred_root = args.work_root / "preds"
    c_id = "C_t2_s42"
    experiments = [
        ("L1_t2_s42", "L1", 0),
        (c_id, "C", 0),
        *((f"S_t2_w{weight}_s42", "S", weight) for weight in config["gan_adv_weights"]),
    ]
    c_best = ckpt_root / c_id / "best.pt"

    def export(run_id: str, checkpoint: Path, keys: tuple[str, ...], history: list[dict]) -> None:
        destination = pred_root / run_id
        meta_path = destination / "run_meta.json"
        if meta_path.exists():
            metadata = json.loads(meta_path.read_text())
            existing = {path.stem for path in (destination / "pilot_val").glob("*.npz")}
            if (
                existing == set(val)
                and metadata.get("git_commit") == source_commit
                and metadata.get("ckpt_sha256") == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            ):
                print(f"{run_id}: already exported {len(existing)} cases", flush=True)
                return
            raise RuntimeError(f"{destination}: existing export differs from the expected run")
        torch.manual_seed(config["seed"])
        export_predictions(
            run_id=run_id, split="pilot_val", keys=keys, proc_root=args.proc_root,
            pred_root=pred_root, split_file=args.split_file, config=args.config, ckpt=checkpoint,
            device_name=str(device), batch_size=config["batch_size"],
            mc_passes=config["mc_passes"] if "mc_var" in keys else 0,
            amp_dtype=amp_dtype, source_commit=source_commit,
            training_hours=sum(row["epoch_seconds"] for row in history) / 3600,
            cu_used=sum(row["cu_estimate"] for row in history), cu_per_hour=args.cu_per_hour,
        )
        print(f"{run_id}: exported {len(val)} cases", flush=True)

    for run_id, kind, weight in experiments:
        checkpoint, history = fit(
            run_id, kind, dataset, validation, config, device, amp_dtype, ckpt_root / run_id,
            args.workers, args.cu_per_hour, source_commit, split_sha256,
            c_best=c_best, adv_weight=weight,
        )
        export(run_id, checkpoint, ("mu", "b", "mc_var") if kind == "C" else ("x",), history)

    c = torch.load(c_best, map_location="cpu", weights_only=True)
    s = torch.load(ckpt_root / "S_t2_w1_s42" / "last.pt", map_location="cpu", weights_only=True)
    for alpha in config["dni_alphas"]:
        run_id = f"DNI_t2_w1_a{alpha}"
        directory = ckpt_root / run_id
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint = directory / "blend.pt"
        if not checkpoint.exists():
            save_checkpoint({
                "model": interpolate(c["model"], s["model"], alpha),
                "epoch": s["epoch"],
                "c_epoch": c["epoch"],
                "alpha": alpha,
            }, checkpoint)
        export(run_id, checkpoint, ("x",), [])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proc_root", type=Path, required=True)
    parser.add_argument("--work_root", type=Path, required=True)
    parser.add_argument("--cache_root", type=Path, required=True)
    parser.add_argument("--split_json", dest="split_file", type=Path, default=Path("data/split.json"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--source_commit")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cu_per_hour", type=float, default=0.0)
    args = parser.parse_args()
    if args.workers < 0 or not math.isfinite(args.cu_per_hour) or args.cu_per_hour < 0:
        parser.error("workers and cu_per_hour must be nonnegative")
    run(args)


if __name__ == "__main__":
    main()
