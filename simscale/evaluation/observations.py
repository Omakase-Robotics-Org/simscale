"""Prepare camera observations for public policy evaluation."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def downsample_policy_rgb(observations: dict, factor: int) -> dict:
    """Area-average policy RGB images while preserving the batched observation map."""
    if factor < 1:
        raise ValueError("image_downsample_factor must be positive")
    if factor == 1:
        return observations
    policy = observations["policy"]
    resized = dict(policy)
    for key, image in policy.items():
        if not key.endswith("_camera_rgb"):
            continue
        if image.ndim != 4 or image.shape[-1] != 3:
            raise ValueError(f"Expected batched RGB image for {key}, got {tuple(image.shape)}")
        if image.shape[1] % factor or image.shape[2] % factor:
            raise ValueError(f"RGB image {key} dimensions must be divisible by {factor}")
        channels_first = image.permute(0, 3, 1, 2).float()
        averaged = F.avg_pool2d(channels_first, kernel_size=factor, stride=factor)
        if image.dtype == torch.uint8:
            averaged = averaged.round()
        resized[key] = averaged.to(image.dtype).permute(0, 2, 3, 1).contiguous()
    return {**observations, "policy": resized}
