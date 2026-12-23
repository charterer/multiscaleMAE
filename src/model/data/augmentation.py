"""Training transformations for multiplexed tissue images."""

import math
from functools import partial

import torch
from torchvision import transforms


HISTORICAL_JITTER = 0.3


def validate_sigma(value):
    sigma = float(value)
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("Channel jitter sigma must be finite and nonnegative")
    return sigma


def channel_augment(image, sigma=HISTORICAL_JITTER):
    """Apply one independent log-normal gain per channel, shared across its pixels."""
    sigma = validate_sigma(sigma)
    if sigma == 0:
        return image
    channels = image.shape[0]
    scale = torch.normal(torch.zeros(channels), torch.full((channels,), sigma))
    return image * scale.exp().to(image.device)[:, None, None]


def random_right_angle_rotation(image):
    """Rotate by a multiple of 90 degrees without changing physical coverage."""
    turns = int(torch.randint(0, 4, size=(1,)).item())
    return torch.rot90(image, turns, dims=(-2, -1))


def make_transform(pipeline, input_size=224, augmentation="historical",
                   channel_jitter_sigma=HISTORICAL_JITTER):
    jitter = partial(channel_augment, sigma=validate_sigma(channel_jitter_sigma))
    if augmentation == "fixed_scale":
        # These operations and their order match the two UVA training runs per panel.
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((input_size, input_size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.Lambda(random_right_angle_rotation),
            jitter,
        ])
    if augmentation == 'historical':
        # Restored from the separate archived SCME/LTME training implementations.
        center = input_size if pipeline.upper() == 'SCME' else int(input_size * .7)
        lower = .8 if pipeline.upper() == 'SCME' else .5
        return transforms.Compose([
            transforms.ToTensor(), transforms.Resize(input_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.RandomRotation(180, interpolation=transforms.InterpolationMode.BILINEAR, expand=True),
            transforms.CenterCrop(center),
            transforms.RandomResizedCrop(input_size, scale=(lower, 1.), ratio=(1., 1.)),
            transforms.RandomHorizontalFlip(), jitter,
        ])
    if augmentation != 'fixed_window':
        raise ValueError('Unknown augmentation')
    return transforms.Compose([
        transforms.ToTensor(), transforms.Resize((input_size, input_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.Lambda(random_right_angle_rotation), transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(), jitter,
    ])

