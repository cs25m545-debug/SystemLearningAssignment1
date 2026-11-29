import copy
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

BITS = (2, 4, 8)


def check_bits(bits):
    if type(bits) is not int or bits not in BITS:
        raise ValueError(f"bits must be one of {BITS}")


def pack_codes(codes, bits):
    """Little-endian bit fields; no quantization/compression library is used."""
    check_bits(bits)
    if codes.dtype != torch.uint8:
        raise TypeError("codes must be uint8")
    codes = codes.detach().cpu().flatten()
    if codes.numel() and int(codes.max()) >= 2**bits:
        raise ValueError("code exceeds bit width")
    per_byte = 8 // bits
    padding = (-codes.numel()) % per_byte
    if padding:
        codes = torch.cat((codes, torch.zeros(padding, dtype=torch.uint8)))
    fields = codes.reshape(-1, per_byte)
    packed = torch.zeros(fields.shape[0], dtype=torch.uint8)
    for index in range(per_byte):
        packed |= fields[:, index] << (bits * index)
    return packed


def unpack_codes(packed, bits, count):
    check_bits(bits)
    if count < 0 or packed.numel() != math.ceil(count * bits / 8):
        raise ValueError("packed length does not match count")
    packed = packed.detach().cpu()
    fields = [(packed >> (bits * index)) & (2**bits - 1) for index in range(8 // bits)]
    return torch.stack(fields, dim=1).flatten()[:count]


def tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def state_bytes(module):
    """Unique live tensor storage, including all BN buffers and headers."""
    seen, total = set(), 0
    for tensor in list(module.parameters()) + list(module.buffers()):
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr())
        if key not in seen:
            seen.add(key)
            total += storage.nbytes()
    return total


@dataclass
class PackedActivation:
    data: torch.Tensor
    scale: torch.Tensor
    header: torch.Tensor

    @classmethod
    def encode(cls, value, bits):
        check_bits(bits)
        value = value.detach().float().cpu()
        if not torch.isfinite(value).all():
            raise FloatingPointError("Cannot pack nonfinite activations")
        qmax = 2 ** (bits - 1) - 1
        scale = value.abs().amax().reshape(1) / qmax
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        codes = (value / scale).round().clamp(-qmax, qmax) + qmax
        header = torch.tensor([bits, *value.shape], dtype=torch.int64)
        return cls(pack_codes(codes.to(torch.uint8), bits), scale, header)

    def decode(self, device):
        bits, *shape = self.header.tolist()
        codes = unpack_codes(self.data, bits, math.prod(shape)).float()
        return ((codes - (2 ** (bits - 1) - 1)) * self.scale).reshape(shape).to(device)

    @property
    def nbytes(self):
        return sum(tensor_bytes(t) for t in (self.data, self.scale, self.header))


class PackedWeight(nn.Module):
    def __init__(self, weight, bits):
        super().__init__()
        check_bits(bits)
        weight = weight.detach().float().cpu()
        if not torch.isfinite(weight).all():
            raise FloatingPointError("Cannot pack nonfinite weights")
        qmax = 2 ** (bits - 1) - 1
        dims = tuple(range(1, weight.ndim))
        scale = weight.abs().amax(dim=dims, keepdim=True) / qmax
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        codes = (weight / scale).round().clamp(-qmax, qmax) + qmax
        self.register_buffer("data", pack_codes(codes.to(torch.uint8), bits))
        self.register_buffer("scale", scale.flatten())
        self.register_buffer("header", torch.tensor([bits, *weight.shape], dtype=torch.int64))

    def decode(self, device):
        bits, *shape = self.header.tolist()
        codes = unpack_codes(self.data, bits, math.prod(shape)).float().reshape(shape)
        scale = self.scale.cpu().reshape(shape[0], *([1] * (len(shape) - 1)))
        return ((codes - (2 ** (bits - 1) - 1)) * scale).to(device)


class PackedConv(nn.Module):
    def __init__(self, source, bits):
        super().__init__()
        self.weight = PackedWeight(source.weight, bits)
        self.register_buffer(
            "bias", None if source.bias is None else source.bias.detach().cpu().clone()
        )
        self.stride, self.padding = source.stride, source.padding
        self.dilation, self.groups = source.dilation, source.groups

    def forward(self, value):
        weight = self.weight.decode(value.device)
        bias = None if self.bias is None else self.bias.to(value.device)
        return F.conv2d(value, weight, bias, self.stride, self.padding, self.dilation, self.groups)


class PackedLinear(nn.Module):
    def __init__(self, source, bits):
        super().__init__()
        self.weight = PackedWeight(source.weight, bits)
        self.register_buffer(
            "bias", None if source.bias is None else source.bias.detach().cpu().clone()
        )

    def forward(self, value):
        bias = None if self.bias is None else self.bias.to(value.device)
        return F.linear(value, self.weight.decode(value.device), bias)


def replace_weights(module, bits):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d):
            setattr(module, name, PackedConv(child, bits))
        elif isinstance(child, nn.Linear):
            setattr(module, name, PackedLinear(child, bits))
        else:
            replace_weights(child, bits)


class CompressedMobileNet(nn.Module):
    """Packed persistent weights and packed feature-block boundary activations.

    Arithmetic uses ordinary FP32 operators with one decoded layer at a time.
    Residuals/internal block tensors stay FP32; this is not an integer kernel.
    """

    def __init__(self, source, weight_bits, activation_bits, device="cpu"):
        super().__init__()
        check_bits(weight_bits)
        check_bits(activation_bits)
        source_weights = [
            m.weight for m in source.modules() if isinstance(m, (nn.Conv2d, nn.Linear))
        ]
        self.baseline_model_bytes = state_bytes(source)
        self.baseline_weight_bytes = sum(tensor_bytes(w) for w in source_weights)
        self.largest_decoded_weight_bytes = max(tensor_bytes(w) for w in source_weights)
        model = copy.deepcopy(source).cpu().eval()
        replace_weights(model, weight_bits)
        self.features = model.features
        self.classifier = model.classifier
        self.activation_bits = activation_bits
        self.device = torch.device(device)
        # Keep packed tensors on CPU; only small BN state lives on the compute device.
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.to(self.device)
        self.boundary_stats = []

    def forward(self, images):
        self.boundary_stats = []
        state = images.to(self.device)
        for block in self.features:
            if isinstance(state, PackedActivation):
                decoded = state.decode(self.device)
                del state
            else:
                decoded = state
                del state
            output = block(decoded)
            del decoded
            state = PackedActivation.encode(output, self.activation_bits)
            self.boundary_stats.append(
                {"fp32_bytes": tensor_bytes(output), "packed_bytes": state.nbytes}
            )
            del output
        decoded = state.decode(self.device)
        del state
        pooled = decoded.mean(dim=(2, 3))
        del decoded
        return self.classifier(pooled)

    def memory(self):
        weights = [m for m in self.modules() if isinstance(m, PackedWeight)]
        return {
            "baseline_model_bytes": self.baseline_model_bytes,
            "packed_model_bytes": state_bytes(self),
            "baseline_weight_bytes": self.baseline_weight_bytes,
            "packed_weight_bytes": sum(state_bytes(w) for w in weights),
            "weight_payload_bytes": sum(tensor_bytes(w.data) for w in weights),
            "weight_scale_bytes": sum(tensor_bytes(w.scale) for w in weights),
            "weight_header_bytes": sum(tensor_bytes(w.header) for w in weights),
            "largest_decoded_weight_bytes": self.largest_decoded_weight_bytes,
            "boundary_fp32_bytes": sum(s["fp32_bytes"] for s in self.boundary_stats),
            "boundary_packed_bytes": sum(s["packed_bytes"] for s in self.boundary_stats),
            "max_boundary_fp32_bytes": max(s["fp32_bytes"] for s in self.boundary_stats),
            "max_boundary_packed_bytes": max(s["packed_bytes"] for s in self.boundary_stats),
        }
