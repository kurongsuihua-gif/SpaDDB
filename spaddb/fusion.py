"""Paired-site fusion with one attention map for learned and canonical values."""

import torch
from torch import nn


class Fusion(nn.Module):
    """One cross-attention across latent groups at each registered site."""

    def __init__(self, dim, heads, groups):
        super().__init__()
        self.groups = groups
        width = dim // groups
        self.left = nn.Linear(width, dim)
        self.right = nn.Linear(width, dim)
        self.group_id = nn.Parameter(torch.randn(groups, dim) / dim**0.5)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
        # Favor matching groups in the aligned bases while allowing cross-group mixing.
        self.register_buffer("group_bias", 2.0 * torch.eye(groups), persistent=False)

    def forward(self, first, second):
        shape = (self.groups, -1)
        q = self.left(first.unflatten(-1, shape)) + self.group_id
        grouped_second = second.unflatten(-1, shape)
        mem = self.right(grouped_second) + self.group_id
        attn, weights = self.attn(
            q, mem, mem, attn_mask=self.group_bias, need_weights=True, average_attn_weights=True
        )
        x = self.out(q + attn).flatten(1)
        update = nn.functional.layer_norm(x, (x.shape[-1],))
        attended_second = (weights @ grouped_second).flatten(1)
        return update, attended_second


class AnchoredFusion(nn.Module):
    def __init__(self, ca, w, residual):
        super().__init__()
        self.ca = ca
        self.w = float(w)
        self.coefficient = nn.Parameter(torch.tensor(float(residual)))

    def forward(self, r, a):
        update, attended_second = self.ca(r, a)
        return self.w * r + (1 - self.w) * attended_second + self.coefficient * update
