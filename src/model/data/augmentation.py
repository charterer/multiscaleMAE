import torch
from torchvision import transforms

def channel_augment(image):
    num_channels = image.shape[0]
    augmented_image = image * torch.exp(
        torch.normal(torch.zeros(num_channels), torch.ones(num_channels) * 0.3)
            .unsqueeze(1).unsqueeze(2))
    return augmented_image


def random_right_angle_rotation(image):
    """Rotate by a multiple of 90 degrees without changing physical coverage."""
    turns = int(torch.randint(0, 4, size=(1,)).item())
    return torch.rot90(image, turns, dims=(-2, -1))


def make_transform(pipeline, input_size=224, augmentation='historical'):
    if augmentation == 'historical':
        # Restored from the separate archived SCME/LTME training implementations.
        center = input_size if pipeline.upper() == 'SCME' else int(input_size * .7)
        lower = .8 if pipeline.upper() == 'SCME' else .5
        return transforms.Compose([
            transforms.ToTensor(), transforms.Resize(input_size, interpolation=2),
            transforms.RandomRotation(180, interpolation=transforms.InterpolationMode.BILINEAR, expand=True),
            transforms.CenterCrop(center),
            transforms.RandomResizedCrop(input_size, scale=(lower, 1.), ratio=(1., 1.)),
            transforms.RandomHorizontalFlip(), channel_augment,
        ])
    if augmentation != 'fixed_window':
        raise ValueError('Unknown augmentation')
    return transforms.Compose([
        transforms.ToTensor(), transforms.Resize((input_size,input_size), interpolation=2),
        transforms.Lambda(random_right_angle_rotation), transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(), channel_augment,
    ])

