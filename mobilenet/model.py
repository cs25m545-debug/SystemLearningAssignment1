from torch import nn
from torchvision.models import mobilenet_v2


def make_model(width_mult=1.0, dropout=0.2):
    model = mobilenet_v2(
        weights=None,
        num_classes=10,
        width_mult=width_mult,
        dropout=dropout,
        norm_layer=lambda channels: nn.BatchNorm2d(channels, eps=1e-5, momentum=0.1),
    )
    # CIFAR-10 needs less downsampling than ImageNet's 224-pixel inputs.
    model.features[0][0].stride = (1, 1)
    model.features[2].conv[1][0].stride = (1, 1)
    return model
