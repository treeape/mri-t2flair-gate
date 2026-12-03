"""FP32 population variance of the U-Net mean over dropout samples."""

import torch
from torch import nn


def mean_variance(model: nn.Module, inputs: torch.Tensor, passes: int) -> torch.Tensor:
    if passes < 2:
        raise ValueError("MC dropout requires at least two passes")
    modules = [module for module in model.modules() if isinstance(module, nn.Dropout)]
    training_modes = [module.training for module in modules]
    for module in modules:
        module.train()
    try:
        mean = model(inputs)[:, 0].float()
        squared_differences = torch.zeros_like(mean)
        for step in range(2, passes + 1):
            sample = model(inputs)[:, 0].float()
            difference = sample - mean
            mean = mean + difference / step
            squared_differences += difference * (sample - mean)
        return (squared_differences / passes).clamp_min_(0)
    finally:
        for module, was_training in zip(modules, training_modes):
            module.train(was_training)
