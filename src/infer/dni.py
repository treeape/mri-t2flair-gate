"""Interpolate corresponding U-Net parameter tensors for a fixed DNI alpha."""

import torch


def interpolate(
    conservative: dict[str, torch.Tensor],
    sharp: dict[str, torch.Tensor],
    alpha: float,
) -> dict[str, torch.Tensor]:
    if not 0 <= alpha <= 1 or conservative.keys() != sharp.keys():
        raise ValueError("DNI needs matching state dicts and an alpha in [0, 1]")
    result = {}
    for name, start in conservative.items():
        end = sharp[name]
        if start.shape != end.shape or start.dtype != end.dtype or not start.is_floating_point():
            raise ValueError(f"DNI requires matching floating-point tensors for {name}")
        result[name] = torch.lerp(start, end, alpha)
    return result
