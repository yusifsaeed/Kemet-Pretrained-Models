"""Inference-only MaxViT Tiny TF 224 for Kemet's timm state dict.

Fixed-size implementation for offline PyTorch deployments. Keep module
names aligned with the Kaggle export so strict loading checks every layer.
Architecture reference: https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/maxxvit.py
"""
from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F


def layers(**modules):
    return nn.Sequential(OrderedDict(modules))


def conv3(inputs, outputs, down=False, groups=1, bias=True):
    # All stride-two inputs are even. TF SAME pads only bottom and right.
    return nn.Conv2d(inputs, outputs, 3, 2 if down else 1, 0 if down else 1,
                     groups=groups, bias=bias)


def activate(x):
    return F.gelu(x, approximate="tanh")


class MBConv(nn.Module):
    def __init__(self, inputs, channels, down):
        super().__init__()
        mid = channels * 4
        self.down = down
        self.shortcut = layers(pool=nn.AvgPool2d(2)) if down else nn.Identity()
        if inputs != channels:
            self.shortcut.add_module("expand", nn.Conv2d(inputs, channels, 1))
        self.pre_norm = nn.BatchNorm2d(inputs, eps=1e-3)
        self.conv1_1x1 = nn.Conv2d(inputs, mid, 1, bias=False)
        self.norm1 = nn.BatchNorm2d(mid, eps=1e-3)
        self.conv2_kxk = conv3(mid, mid, down, groups=mid, bias=False)
        self.norm2 = nn.BatchNorm2d(mid, eps=1e-3)
        self.se = layers(fc1=nn.Conv2d(mid, channels // 4, 1), act=nn.SiLU(),
                         fc2=nn.Conv2d(channels // 4, mid, 1), gate=nn.Sigmoid())
        self.conv3_1x1 = nn.Conv2d(mid, channels, 1)

    def forward(self, x):
        skip = self.shortcut(x)
        x = activate(self.norm1(self.conv1_1x1(self.pre_norm(x))))
        if self.down:
            x = F.pad(x, (0, 1, 0, 1))
        x = activate(self.norm2(self.conv2_kxk(x)))
        weights = self.se(x.mean((2, 3), keepdim=True))
        return skip + self.conv3_1x1(x * weights)


class Attention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.heads = channels // 32
        self.qkv = nn.Linear(channels, channels * 3)
        self.proj = nn.Linear(channels, channels)
        self.rel_pos = nn.Module()
        self.rel_pos.relative_position_bias_table = nn.Parameter(torch.empty(self.heads, 13, 13))
        # 49 x 49 pairs of key-minus-query offsets in a 7 x 7 partition.
        coords = torch.cartesian_prod(torch.arange(7), torch.arange(7))
        offsets = coords[None, :] - coords[:, None] + 6
        self.register_buffer("indices", offsets[..., 0] * 13 + offsets[..., 1], persistent=False)

    def forward(self, tokens):
        n, length, channels = tokens.shape
        qkv = self.qkv(tokens).reshape(n, length, 3, self.heads, 32)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        bias = self.rel_pos.relative_position_bias_table.flatten(1)[:, self.indices]
        values = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.proj(values.transpose(1, 2).reshape(n, length, channels))


class Partition(nn.Module):
    def __init__(self, channels, grid):
        super().__init__()
        self.grid = grid
        self.norm1 = nn.LayerNorm(channels)
        self.attn = Attention(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = layers(fc1=nn.Linear(channels, 4 * channels), act=nn.GELU(approximate="tanh"),
                          fc2=nn.Linear(4 * channels, channels))

    def forward(self, x):
        b, c, h, w = x.shape
        rows, cols = h // 7, w // 7
        # Work on contiguous windows first, then on interleaved grids.
        if self.grid:
            parts = x.reshape(b, c, 7, rows, 7, cols).permute(0, 3, 5, 2, 4, 1)
        else:
            parts = x.reshape(b, c, rows, 7, cols, 7).permute(0, 2, 4, 3, 5, 1)
        tokens = parts.reshape(-1, 49, c)
        tokens = tokens + self.attn(self.norm1(tokens))
        tokens = tokens + self.mlp(self.norm2(tokens))
        parts = tokens.view(b, rows, cols, 7, 7, c)
        order = (0, 5, 3, 1, 4, 2) if self.grid else (0, 5, 1, 3, 2, 4)
        return parts.permute(order).reshape(b, c, h, w)


def maxvit_tiny(num_classes):
    stem = layers(pad=nn.ZeroPad2d((0, 1, 0, 1)), conv1=conv3(3, 64, down=True),
                  norm1=nn.BatchNorm2d(64, eps=1e-3), act=nn.GELU(approximate="tanh"),
                  conv2=conv3(64, 64))
    stages = nn.Sequential()
    inputs = 64
    for channels, depth in zip((64, 128, 256, 512), (2, 2, 5, 2)):
        blocks = nn.Sequential()
        for index in range(depth):
            blocks.append(layers(conv=MBConv(inputs, channels, index == 0),
                                 attn_block=Partition(channels, False),
                                 attn_grid=Partition(channels, True)))
            inputs = channels
        stages.append(layers(blocks=blocks))
    head = layers(pool=nn.AdaptiveAvgPool2d(1), flatten=nn.Flatten(), norm=nn.LayerNorm(512),
                  pre_logits=layers(fc=nn.Linear(512, 512), act=nn.Tanh()),
                  fc=nn.Linear(512, num_classes))
    return layers(stem=stem, stages=stages, head=head)
