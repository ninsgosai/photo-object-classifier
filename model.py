"""CNN architectures for CIFAR-10 classification."""

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class BaselineCNN(nn.Module):
    """Two-convolution network specified for the assignment baseline.

    Spatial path for a 32x32 input: 32 -> 16 after the first pool, then 8
    after the second pool. The classifier therefore sees 64 * 8 * 8 features.
    CrossEntropyLoss applies the softmax, so this module returns logits.
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

    @property
    def first_conv(self):
        return self.features[0]

    @property
    def last_conv(self):
        return self.features[3]


class ConvBlock(nn.Module):
    """Two 3x3 convolutions, batch norm, ReLU, then 2x2 max pooling."""

    def __init__(self, in_channels, out_channels, dropout):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.pool = nn.MaxPool2d(2)
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x):
        x = nn.functional.relu(self.bn1(self.conv1(x)), inplace=True)
        x = nn.functional.relu(self.bn2(self.conv2(x)), inplace=True)
        x = self.pool(x)
        return self.drop(x)


class AdvancedCNN(nn.Module):
    """Mini-VGG network with four blocks and global average pooling.

    Channels increase 32 -> 64 -> 128 -> 256. Four pooling stages reduce a
    32x32 map to 2x2, and global average pooling then collapses each map to
    one number. That keeps the classifier small compared with flattening a
    large feature volume.
    """

    def __init__(self, num_classes=10):
        super().__init__()
        channels = (32, 64, 128, 256)
        dropouts = (0.05, 0.10, 0.20, 0.30)
        blocks = []
        in_channels = 3
        for out_channels, dropout in zip(channels, dropouts):
            blocks.append(ConvBlock(in_channels, out_channels, dropout))
            in_channels = out_channels
        self.blocks = nn.ModuleList(blocks)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(channels[-1], num_classes)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        x = self.gap(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)

    @property
    def first_conv(self):
        return self.blocks[0].conv1

    @property
    def last_conv(self):
        return self.blocks[-1].conv2


class ImageNetResNet18(nn.Module):
    """ImageNet ResNet-18 with a new 10-way classification layer.

    CIFAR-10 images stay 32x32 in the data loader. This module upsamples them
    to 224x224 on the device that runs the forward pass, which is the size
    the pretrained stem expects. pretrained=False skips the weight download
    and is what checkpoint loading uses.
    """

    def __init__(self, num_classes=10, pretrained=True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        if x.shape[-2:] != (224, 224):
            x = nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        return self.backbone(x)

    @property
    def first_conv(self):
        return self.backbone.conv1

    @property
    def last_conv(self):
        return self.backbone.layer4[-1].conv2


def build_resnet18(num_classes=10, pretrained=True):
    return ImageNetResNet18(num_classes=num_classes, pretrained=pretrained)


def create_model(name, pretrained=True):
    """Return one of the three supported architectures."""
    if name == "baseline":
        return BaselineCNN()
    if name == "advanced":
        return AdvancedCNN()
    if name == "resnet18":
        return build_resnet18(pretrained=pretrained)
    raise ValueError(f"Unknown model '{name}'.")


def count_parameters(model):
    """Number of trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
