"""ResNet-18 adapted to 32x32 inputs, trained from scratch (no pretrained weights).

torchvision's ResNet-18 is built for 224x224 ImageNet images: a 7x7 stride-2
stem followed by max-pooling reduces a 32x32 image to 8x8 before the first
residual stage. The common CIFAR adaptation (like the 3x3 first layer He et
al., 2016, used for their CIFAR-10 networks) replaces the stem by a 3x3
stride-1 convolution and removes the max-pool, so the four stages operate at
32, 16, 8 and 4 pixels. About 11.2M parameters.
"""
import torch.nn as nn
import torchvision


def resnet18_cifar(num_classes: int = 10) -> nn.Module:
    model = torchvision.models.resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
