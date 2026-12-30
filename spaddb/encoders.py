"""Single-slice encoders. The caller masks Y and retains the full site axis."""

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F


class MolecularEncoder(nn.Module):
    """Mix molecular columns by low-rank attention, then encode each site.

    The visible profiles determine a shared feature attention kernel. Values
    stay within each site, as do the subsequent group Transformer tokens.
    """

    def __init__(self, features, dim=32, heads=4):
        super().__init__()
        groups = min(features, 8)
        self.pool = nn.Linear(features, groups * 4, bias=False)
        self.embed = nn.Linear(4, dim, bias=False)
        self.group_id = nn.Parameter(torch.randn(groups, dim) / dim**0.5)
        self.transformer = nn.TransformerEncoderLayer(
            dim,
            heads,
            dim_feedforward=2 * dim,
            dropout=0.0,
            # Keep the same GELU in training and inference on CPU and CUDA.
            activation=partial(F.gelu, approximate="none"),
            batch_first=True,
            norm_first=True,
        )

    def _feature_factors(self, y):
        """Return F x G factors Q and K of the row-stochastic kernel Q K^T."""
        signatures = self.pool.weight.T.unflatten(-1, (-1, 4))
        projections, offsets = signatures.chunk(2, dim=-1)
        # Measure each feature against learned group profiles. Even standardized
        # columns retain cross-moments. Masked rows contribute to neither sum nor count.
        count = y.any(dim=1).sum().clamp_min(1)
        moments = y.T @ (y @ projections.flatten(1)) / count
        q, k = (offsets + moments.reshape_as(offsets).tanh()).unbind(-1)
        return q.softmax(dim=1), k.softmax(dim=0)

    def forward(self, y):
        q, k = self._feature_factors(y)
        # Y + Y (Q K^T)^T via an N x G intermediate, preserving zero rows.
        y = torch.addmm(y, y @ k, q.T)
        # Factor F -> (groups x 4) -> (groups x D), sharing the lift across groups.
        groups = self.pool(y).unflatten(-1, (-1, 4))
        tokens = self.embed(groups) + self.group_id
        x = self.transformer(tokens).mean(dim=1)
        return F.layer_norm(x, (x.shape[-1],))


@torch.no_grad()
def _knn(coords, neighbors):
    """Return self and up to k neighbors for each distinct coordinate."""
    n = len(coords)
    k = min(neighbors, n - 1)
    rows = torch.arange(n, device=coords.device)
    blocks = []
    for block in rows.split(256):
        distances = torch.cdist(coords[block], coords, compute_mode="donot_use_mm_for_euclid_dist")
        distances.scatter_(1, block[:, None], torch.inf)
        # Unique coordinates are sorted, so tied neighbors follow coordinate order.
        blocks.append(distances.argsort(dim=1, stable=True)[:, :k].contiguous())
    return torch.cat((rows[:, None], torch.cat(blocks)), dim=1)


def spatial_graph(coords, neighbors):
    """One immutable neighborhood per slice, shared across masked views."""
    points, location, counts = torch.unique(
        coords.detach(), dim=0, sorted=True, return_inverse=True, return_counts=True
    )
    return _knn(points, neighbors)[location], location, counts


class _NeighborhoodLayer(nn.Module):
    """One pre-norm Transformer layer with graph-local keys and values."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)
        )

    def forward(self, x, graph, location, counts):
        n, dim = x.shape
        q, kv = self.qkv(self.norm(x)).split((dim, 2 * dim), dim=-1)
        # Co-located sites keep separate queries but contribute one mean key/value.
        pooled = kv.new_zeros((len(counts), 2 * dim))
        pooled.index_add_(0, location, kv)
        pooled = pooled / counts[:, None]
        k, v = pooled.view(len(counts), 2, self.heads, -1).unbind(1)
        message = F.scaled_dot_product_attention(
            q.reshape(n, self.heads, 1, -1), k[graph].transpose(1, 2), v[graph].transpose(1, 2)
        )
        x = x + self.out(message.flatten(1))
        return x + self.ffn(x)


class SpatialEncoder(nn.Module):
    """Map masked molecular values and 2D coordinates to XT on a two-hop graph."""

    def __init__(self, features, dim=32, heads=4, neighbors=8):
        super().__init__()
        self.neighbors = neighbors
        self.values = nn.Linear(features, dim)
        self.position = nn.Linear(2, dim, bias=False)
        self.layers = nn.ModuleList(_NeighborhoodLayer(dim, heads) for _ in range(2))

    def forward(self, y, coords, *, graph=None):
        coords = coords.to(y)
        if graph is None:
            graph = spatial_graph(coords, self.neighbors)
        coords = coords - coords.amin(dim=0)
        # A single scale per slice preserves aspect ratio, including thin slices.
        coords = coords / coords.amax().clamp_min(torch.finfo(coords.dtype).eps)
        x = self.values(y) + self.position(coords)
        for layer in self.layers:
            x = layer(x, *graph)
        # Fixed scale for the moving regression target b and the ODE condition.
        return F.layer_norm(x, (x.shape[-1],))


class AnchoredMolecular(nn.Module):
    def __init__(self, core, projection, residual):
        super().__init__()
        self.core = core
        self.register_buffer("basis", projection.clone())
        self.coefficient = nn.Parameter(torch.tensor(float(residual)))

    def forward(self, y):
        return y @ self.basis + self.coefficient * self.core(y)


class AnchoredSpatial(nn.Module):
    def __init__(self, core, projection, residual, steps, strength, edge=None):
        super().__init__()
        self.core = core
        self.neighbors = core.neighbors
        self.register_buffer("basis", projection.clone())
        self.steps = steps
        self.strength = strength
        self.edge = edge
        if edge is not None:
            dim = projection.size(1)
            self.metric = nn.Linear(dim, dim, bias=False)
            nn.init.eye_(self.metric.weight)
        self.coefficient = nn.Parameter(torch.tensor(float(residual)))

    def forward(self, y, coords, *, graph=None):
        if graph is None:
            graph = spatial_graph(coords, self.neighbors)
        ids, loc, count = graph
        h = y @ self.basis
        for _ in range(self.steps):
            values = h.new_zeros(len(count), h.shape[1]).index_add_(0, loc, h) / count[:, None]
            if self.edge is None:
                update = values[ids].mean(1)
            else:
                y0 = nn.functional.normalize(self.metric(values), dim=-1)
                # The query and key projections share a learned metric.
                w = torch.softmax((y0[ids[:, 1:]] * y0[ids[:, 0:1]]).sum(-1) / self.edge, dim=1)
                update = (values[ids[:, 1:]] * w.unsqueeze(-1)).sum(1)
            h = h.lerp(update, self.strength)
        return h + self.coefficient * self.core(y, coords, graph=graph)
