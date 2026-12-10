"""Fully connected network (multi-layer perceptron) on raw CIFAR-10 pixels.

Each 32x32x3 image is flattened to a 3,072-dimensional vector, so the network
has no notion of which pixels are neighbours: this is what separates it from
the CNN. Every hidden layer is Linear -> ReLU -> Dropout; the output layer gives
10 class scores (softmax / cross-entropy is applied in the loss).
"""
import torch.nn as nn

INPUT_DIM = 32 * 32 * 3


def mlp(hidden: list[int] | tuple[int, ...], num_classes: int = 10, dropout: float = 0.0,
        input_dim: int = INPUT_DIM) -> nn.Module:
    if not hidden:
        raise ValueError('An MLP needs at least one hidden layer (use logistic regression otherwise).')
    if not 0.0 <= dropout < 1.0:
        raise ValueError('dropout must be in [0, 1).')
    layers: list[nn.Module] = [nn.Flatten()]
    width = input_dim
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ReLU(inplace=True)]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        width = h
    layers.append(nn.Linear(width, num_classes))
    return nn.Sequential(*layers)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
