"""Panels b and i. Unit-time Brownian bridge and a single conditional endpoint net."""

from dataclasses import dataclass
from functools import partial
from itertools import islice
from math import isfinite, sqrt
from typing import Callable, Iterator

import torch
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel


def mix(a: Tensor, b: Tensor, t) -> Tensor:
    return t * a + (1 - t) * b


def sample(a: Tensor, b: Tensor, t, sigma: float) -> Tensor:
    """Exact forward marginal at an interior time for Sigma = sigma I."""
    return mix(a, b, t) + sigma * (t * (1 - t)) ** 0.5 * torch.randn_like(a)


def score(z: Tensor, t, a: Tensor, estimate: Tensor, sigma: float) -> Tensor:
    """Score induced by a conditional estimate of the endpoint b."""
    return (mix(a, estimate, t) - z) / (sigma**2 * t * (1 - t))


def velocity(z: Tensor, t, a: Tensor, score: Tensor, q: Tensor) -> Tensor:
    """Probability-flow field for row vectors. Only defined at 0 < t < 1."""
    return (a - z) / (1 - t) - 0.5 * (score @ q.T)


def integrate(a: Tensor, predict: Callable, steps: int, *, first=None) -> Iterator[Tensor]:
    """Reverse probability flow from a at t=1 to the estimated b at t=0.

    With d frozen on each interval, z(t) = t a + (1-t) p(t) gives
    p'(t) = (p(t) - d) / (2 t (1-t)). The finite-slope solution starts
    at p=d. On the last interval the ratio vanishes, so z(0)=d.
    """
    z = a
    yield z
    for k in range(steps):
        t, u = (steps - k) / steps, (steps - k - 1) / steps
        d = first if k == 0 and first is not None else predict(z, t)
        if k == 0:
            p = d
        else:
            ratio = sqrt(u * (1 - t) / (t * (1 - u)))
            p = ratio * p + (1 - ratio) * d
        z = mix(a, p, u)
        yield z


@dataclass
class Path:
    """A fixed source and condition. Hidden target measurements never enter here."""

    start: Tensor
    memory: Tensor
    route: Tensor
    coords: Tensor | None = None
    observed: Tensor | None = None
    cue: Tensor | None = None
    spatial_scale: float = 1.0  # Strength of the H <- O logit bias. Zero disables it.
    cue_mask: Tensor | None = None  # Boolean rows J = H intersect O_source.
    returning: bool = False  # Shared state to target assay.
    region_match: float = 0.0  # Shared J <- O logit bias from predicted Z and observed XT.

    def __post_init__(self):
        if self.observed is not None:
            self.o = self.observed.nonzero().flatten()
            self.h = (~self.observed).nonzero().flatten()


@torch.no_grad()
def _spatial_bias(path, heads, query):
    """Cache only geometry for the fixed O/H partition. Content scores change every step."""
    scale = float(getattr(path, "spatial_scale", 1.0))
    if path.coords is None or heads == 1 or scale == 0:
        return None
    if not isfinite(scale) or scale < 0:
        raise ValueError("spatial_scale must be finite and nonnegative")
    key = (scale, heads, query.device, query.dtype)
    cached = getattr(path, "_spatial_bias", None)
    if cached is not None and cached[0] == key:
        return cached[1]

    xy = path.coords.to(device=query.device)
    # A common scale cancels in d / spacing. Protect tiny units before float32 cdist.
    extent = xy.abs().amax()
    divisor = torch.where((extent > 0) & (extent < 1e-12), extent, 1.0)
    xy = (xy / divisor).float()
    visible = xy[path.o]
    sites = torch.unique(visible, dim=0)
    if len(sites) < 2:
        return None
    # Median nearest distinct observed neighbor. Never materialize the O x O matrix.
    distance = partial(torch.cdist, compute_mode="donot_use_mm_for_euclid_dist")
    nearest = [
        distance(block, sites).topk(2, largest=False).values[:, 1]
        for block in sites.split(256)
    ]
    spacing = torch.cat(nearest).median()
    d = distance(xy[path.h], visible)
    # Subtracting a row constant preserves softmax precision deep inside the gap.
    d.sub_(d.amin(dim=1, keepdim=True)).div_(spacing)
    # Four heads give global support and decay lengths of 9, 3 and 1 site spacings.
    rates = d.new_tensor([0.0] + [3.0 ** -i for i in reversed(range(heads - 1))])
    bias = ((-scale * rates[:, None, None]) * d).to(query.dtype)
    path._spatial_bias = (key, bias)
    return bias


def _attend(layer, q, memory, attn_mask=None):
    # Select the math kernel during the forward pass so backward avoids
    # fused CUDA attention kernels that may use nondeterministic reductions.
    if q.is_cuda and torch.is_grad_enabled() and torch.are_deterministic_algorithms_enabled():
        with sdpa_kernel(SDPBackend.MATH):
            return layer(q, memory, memory, attn_mask=attn_mask, need_weights=False)[0]
    return layer(q, memory, memory, attn_mask=attn_mask, need_weights=False)[0]


class Bridge(nn.Module):
    """One field for both geometries and all modality directions.

    Feature attention runs in each site. Only the regional task adds the
    interactions among missing sites and from the current observed states.
    """

    def __init__(
        self, dim=32, heads=4, groups=4, steps=4, sigma=0.4,
        *, strength=0.70, weight=0.35, cue_pull=0.0,
    ):
        super().__init__()
        if min(groups, heads, steps, sigma) <= 0 or dim % groups or dim % heads:
            raise ValueError("Use positive steps and sigma, and dim divisible by groups and heads")
        self.steps, self.sigma, self.groups = steps, sigma, groups
        width = dim // groups
        self.tokens = nn.Linear(2 * width, dim)
        self.group_id = nn.Parameter(torch.randn(groups, dim) * dim**-0.5)
        self.time = nn.Sequential(nn.Linear(2, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.position = nn.Linear(2, dim, bias=False)
        self.extra = nn.Linear(dim, dim, bias=False)
        self.memory = nn.Linear(width, dim)
        self.within = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.cross = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.self_norm = nn.LayerNorm(dim)
        self.cross_norm = nn.LayerNorm(dim)
        self.collapse = nn.Linear(dim, width)
        self.hole_self = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.read_visible = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.endpoint = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.strength = strength
        self.gain = nn.Parameter(torch.tensor(float(weight)))
        self.cue_pull = float(cue_pull)
        if not 0 <= self.cue_pull <= 1:
            raise ValueError("cue_pull must be between 0 and 1")
        if self.cue_pull:
            nn.init.eye_(self.extra.weight)
        self._init_collapse()

    @torch.no_grad()
    def _init_collapse(self):
        """Align the group projection at z=start before adding tags and attention."""
        # Keep the original RNG order and do the small factorization off CUDA.
        weight = self.tokens.weight.to(device="cpu", dtype=torch.float64)
        left, right = weight.chunk(2, dim=1)
        u, s, vh = torch.linalg.svd(left + right, full_matrices=False)
        if s[-1] > s[0].clamp_min(1) * sqrt(torch.finfo(self.tokens.weight.dtype).eps):
            projection = (vh.T / s) @ u.T
        else:
            # Avoid amplifying near-null directions in a degenerate initialization.
            eye = torch.eye(*left.shape, device=weight.device, dtype=weight.dtype)
            self.tokens.weight.copy_(torch.cat((eye, eye), dim=1) * 0.5)
            projection = eye.T
        self.collapse.weight.copy_(projection)
        self.collapse.bias.copy_(-(projection @ self.tokens.bias.to(weight)))

    def _groups(self, x):
        return x.unflatten(-1, (self.groups, -1))

    def _prepare_tokens(self, z, t, path):
        time = z.new_tensor(t) if isinstance(t, (int, float)) else t
        bias = path.route + self.time(torch.stack((time, time * (1 - time))))
        tok = self.tokens(torch.cat((self._groups(z), self._groups(path.start)), -1))
        tok = tok + self.group_id + bias
        if path.coords is not None:
            xy = path.coords.to(z)
            xy = xy - xy.mean(0)
            tok = tok + self.position(xy / xy.abs().amax().clamp_min(1e-6))[:, None]
        cue = self.extra(path.cue) if path.cue is not None else None
        if cue is not None:
            tok = tok + cue[:, None]
        return tok, cue

    def _correction(self, z, tok, path):
        q = self.self_norm(tok)
        tok = tok + _attend(self.within, q, q)
        mem = self.memory(self._groups(path.memory)) + self.group_id

        if path.observed is None:
            tok = tok + _attend(self.cross, self.cross_norm(tok), mem)
            h = self.collapse(tok).flatten(1)
            if path.returning:
                return h + self.gain * self.endpoint(h)
            return self.endpoint(h)

        # O reads fixed spatial memory. H has no same-site target key/value.
        o, h = path.o, path.h
        visible = tok[o]
        visible = visible + _attend(self.cross, self.cross_norm(visible), mem)
        current = self.collapse(visible).flatten(1)
        if len(current) == len(z):
            return self.endpoint(current)

        # After collapsing feature groups, H attends over H, then all current O.
        # Both sets of rows share the endpoint projection and the same ODE step.
        gap = self.collapse(tok[h]).flatten(1)
        gap = gap + _attend(self.hole_self, gap, gap)
        mask = _spatial_bias(path, self.read_visible.num_heads, gap)
        if path.region_match > 0 and path.cue is not None and path.cue_mask is not None:
            # Match in the aligned basis on J only. All heads still read current O.
            cue = path.cue[h].masked_fill(~path.cue_mask[h, None], 0)
            cue = nn.functional.normalize(cue, dim=-1, eps=1e-6)
            anchor = nn.functional.normalize(path.memory, dim=-1, eps=1e-6)
            bias = (cue @ anchor.T).to(gap.dtype) * path.region_match
            mask = bias if mask is None else mask + bias
        gap = gap + _attend(self.read_visible, gap, current, attn_mask=mask)
        joint = torch.empty_like(z)
        joint[o], joint[h] = current, gap
        return self.endpoint(joint)

    def predict(self, z: Tensor, t, path: Path) -> Tensor:
        """Returns already include their residual in the conditioned token basis."""
        tok, cue = self._prepare_tokens(z, t, path)
        corr = self._correction(z, tok, path)
        if path.returning:
            return corr
        h = z
        if path.coords is not None:
            if path.observed is None:
                h = z.lerp(path.memory, self.strength)
            else:
                h = z.clone()
                h[path.o] = z[path.o].lerp(path.memory, self.strength)
                # Reuse the token projection only at gaps with a measured source.
                if self.cue_pull and cue is not None and path.cue_mask is not None:
                    j = path.cue_mask
                    h[j] = z[j].lerp(cue[j], self.cue_pull)
        return h + self.gain * corr

    def states(self, path: Path, *, first=None) -> Iterator[Tensor]:
        return integrate(path.start, lambda z, t: self.predict(z, t, path), self.steps, first=first)

    def forward(self, path: Path, *, first=None) -> Tensor:
        return next(islice(self.states(path, first=first), self.steps, None))

    def loss(self, path: Path, target: Tensor, *, first=None) -> Tensor:
        """Endpoint regression at one interior time and at the source boundary."""
        target = target.detach()
        t = torch.rand((), device=target.device)
        z = sample(path.start, target, t, self.sigma)
        interior = self.predict(z, t, path)
        if first is None:
            first = self.predict(path.start, 1.0, path)
        error = ((interior - target).square() + (first - target).square()) / 2
        if path.observed is not None and len(path.h):
            return (error[path.o].mean() + error[path.h].mean()) / 2
        return error.mean()

    def supervised(self, path: Path, target: Tensor) -> tuple[Tensor, Tensor]:
        """Reuse only the label-free first prediction between ODE and regression."""
        first = self.predict(path.start, 1.0, path)
        return self(path, first=first), self.loss(path, target, first=first)
