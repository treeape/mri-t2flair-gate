"""Measure 200 synthetic U-Net training steps on a T4 or L4."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from src.models.unet import UNet


def benchmark(device_kind: str) -> dict:
    device = torch.device(device_kind)
    use_cuda = device.type == "cuda"
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")
    gpu = torch.cuda.get_device_name(device) if use_cuda else None
    accelerator = gpu.split()[-1] if gpu else None
    if use_cuda and accelerator not in {"T4", "L4"}:
        raise RuntimeError(f"P0 requires a T4 or L4. Assigned GPU: {gpu}")
    if accelerator == "L4" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The L4 runtime does not support bfloat16.")

    amp_dtype = {"T4": torch.float16, "L4": torch.bfloat16}.get(accelerator)
    batch_size, warmup_steps, steps = (16, 5, 200) if use_cuda else (1, 0, 1)
    if not use_cuda:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(42)
    model = UNet().to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    inputs = torch.rand(batch_size, 3, 240, 240, device=device)
    target = torch.rand(batch_size, 1, 240, 240, device=device)

    def step() -> tuple[torch.Tensor, torch.Size]:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_cuda):
            prediction = model(inputs)
        loss = F.l1_loss(prediction[:, :1].float(), target)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        return loss.detach(), prediction.shape

    for _ in range(warmup_steps):
        step()
    if use_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    start = perf_counter()
    for _ in range(steps):
        loss, output_shape = step()
    if use_cuda:
        torch.cuda.synchronize(device)
    duration = perf_counter() - start
    final_loss = loss.item()
    if output_shape != (batch_size, 2, 240, 240) or not math.isfinite(final_loss):
        raise RuntimeError(f"Unexpected model output: shape={output_shape}, loss={final_loss}")

    return {
        "run_id": "P0_unet_throughput" if use_cuda else "P0_cpu_smoke",
        "device": device.type,
        "gpu": gpu,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda if use_cuda else None,
        "precision": str(amp_dtype or torch.float32),
        "input_shape": list(inputs.shape),
        "output_shape": list(output_shape),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "optimizer": "AdamW",
        "warmup_steps": warmup_steps,
        "timed_steps": steps,
        "timed_seconds": duration,
        "iterations_per_second": steps / duration,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20 if use_cuda else None,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20 if use_cuda else None,
        "final_smoke_loss": final_loss,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--json-out", type=Path, help="Optional result file.")
    args = parser.parse_args()

    result = json.dumps(benchmark(args.device), indent=2)
    if args.json_out is not None:
        args.json_out.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
