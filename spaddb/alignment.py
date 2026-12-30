"""Soft transport, spatial filtering and joint latent readout across slices."""

from itertools import combinations

import torch

from .geometry import operator, smooth


def standardize(h, power=1.0):
    return (h - h.mean(0)) / h.std(0, correction=0).clamp_min(1.0e-5).pow(power)


def project(h, count, power):
    h = h - h.mean(0)
    val, vec = torch.linalg.eigh((h.T @ h).double() / len(h))
    return (h @ vec[:, -count:].flip(1).to(h)) / val[-count:].flip(0).to(h).clamp_min(1.0e-6).pow(
        0.5 * power
    )


def ot_map(a, b, eps=0.16, weight=1.0, iters=50):
    """Use one balanced Sinkhorn plan for both barycentric projections."""
    if not len(a) or not len(b) or eps <= 0 or iters < 1:
        raise ValueError("Balanced OT needs two nonempty slices, positive eps and at least one step.")
    dtype = a.dtype
    if dtype in (torch.float16, torch.bfloat16):
        a, b = a.float(), b.float()

    # Reuse a single pair-sized buffer for squared costs, kernel and transport plan.
    cost = a.square().sum(1, keepdim=True) + b.square().sum(1)
    cost.addmm_(a, b.T, alpha=-2).clamp_min_(0)
    kernel = cost.div_(eps * cost.mean().clamp_min(1.0e-6)).clamp_max_(78).neg_().exp_()
    v = b.new_ones((len(b), 1))
    for _ in range(iters):
        u = 1 / (len(a) * (kernel @ v).clamp_min(1.0e-35))
        v = 1 / (len(b) * (kernel.T @ u).clamp_min(1.0e-35))
    plan = kernel.mul_(u).mul_(v.T)
    ab = plan @ b / plan.sum(1, keepdim=True).clamp_min(1.0e-12)
    ba = plan.T @ a / plan.sum(0)[:, None].clamp_min(1.0e-12)
    if weight != 1.0:
        ab, ba = a.lerp(ab, weight), b.lerp(ba, weight)
    return ab.to(dtype), ba.to(dtype)


def _align_slices(zs, eps, mass):
    """Average the maps from every other slice without feeding projections into later pairs."""
    totals = [torch.zeros_like(x) for x in zs]
    for i, j in combinations(range(len(zs)), 2):
        left, right = ot_map(zs[i], zs[j], eps, mass)
        totals[i].add_(left)
        totals[j].add_(right)
    return torch.cat(totals).div_(len(zs) - 1)


def preserve_edges(z, views, *, hops=1, k=9, rate=0.45, width=1.5):
    ns = [len(v.coords) for v in views]
    ops = [operator(v.coords, k) for v in views]
    for _ in range(hops):
        nxt = []
        for a, (j, w) in zip(z.split(ns), ops):
            other = a[j]
            d2 = (other - a[:, None]).square().sum(-1)
            # A single length, independent of spot class, from local variation.
            bandwidth = d2.median().clamp_min(1.0e-6) * width
            affinities = w * torch.exp(-0.5 * d2 / bandwidth)
            weight = affinities.sum(1, keepdim=True)
            weighted = (affinities[..., None] * other).sum(1)
            nxt.append(a + rate * (weighted - a * weight) / (0.15 + weight))
        z = torch.cat(nxt)
    return z


def coherent(z, views, weight):
    # Give each slice equal influence on the graph residual covariance.
    cov = []
    delta = []
    for x, s in zip(z.split([len(v.coords) for v in views]), views):
        v = x.double() - x.double().mean(0)
        ids, b = operator(s.coords, 6)
        residual = v - (v[ids] * b[..., None]).sum(1)
        cov.append(v.T @ v / len(v))
        delta.append(residual.T @ residual / len(v))
    a = torch.stack(cov).mean(0)
    r = torch.stack(delta).mean(0)
    val, u = torch.linalg.eigh(a)
    d = (val + 0.12 * val.mean()).clamp_min(1.0e-8).sqrt()
    whiten = (u / d) @ u.T
    restore = (u * d) @ u.T
    energy, v = torch.linalg.eigh(whiten @ r @ whiten)
    # Shrink unreliable spatial directions without rotating the latent basis.
    reliability = (1.0 + energy.clamp_min(0) / energy.mean().clamp_min(1.0e-8)).pow(-weight)
    matrix = whiten @ ((v * (reliability / reliability.mean())) @ v.T) @ restore
    return z @ matrix.to(z)


def _local_contrast(z, coords, strength):
    """Enhance locally supported differences in the latent before projection."""
    if not 0.0 <= strength <= 1.0:
        raise ValueError("local_contrast must be in [0, 1].")

    # Count distinct sites as evidence. Co-located rows keep their own Z.
    xy, site, count = torch.unique(
        coords.to(device=z.device, dtype=torch.float64), dim=0, sorted=True,
        return_inverse=True, return_counts=True,
    )
    if len(xy) < 4:  # center, two supporting sites and a contrasting site
        return z
    x = z.float() if z.dtype in (torch.float16, torch.bfloat16) else z
    x = x.new_zeros(len(xy), x.size(1)).index_add_(0, site, x) / count[:, None]
    ids, w = operator(xy, k=24)

    # A fixed neighbor count can span a gap. Taper edges with a Gaussian
    # of width two local spacings, using the tighter end of each edge.
    dist2 = (xy[ids] - xy[:, None]).square().sum(-1)
    spacing2 = dist2[:, 1]  # second closest distinct site
    width2 = 4.0 * torch.minimum(spacing2[:, None], spacing2[ids])
    proximity = torch.exp(-0.5 * dist2 / width2).to(x)
    w = w.to(x) * proximity
    w = w / w.sum(1, keepdim=True).clamp_min(1.0e-12)

    delta = x[ids] - x[:, None]
    d2 = delta.square().sum(-1)

    # Estimate latent density in the inner spatial neighborhood. Use both
    # endpoints' radii so a noisy site cannot set its own large bandwidth.
    inner = d2[:, :8]
    radius = inner.topk(2, largest=False).values[:, 1].clamp_min(1.0e-12).sqrt()
    affinity = torch.exp(-0.5 * d2 / (radius[:, None] * radius[ids]))
    support = (affinity[:, :8] * proximity[:, :8]).topk(2).values[:, 1:2]

    # Compare like neighbors with the whole surround. A small coherent
    # group has more contrasting neighbors than the majority side of an edge.
    near = w * affinity
    near = near / near.sum(1, keepdim=True).clamp_min(1.0e-12)
    detail = ((near - w)[..., None] * delta).sum(1)
    signal = detail.square().sum(1, keepdim=True)
    scatter = (near * d2).sum(1, keepdim=True)
    gain = support * signal / (signal + scatter).clamp_min(1.0e-12)
    return z + (strength * gain * detail)[site].to(z)


def readout(zs, views, c):
    """Read the supplied assay states or shared Z in slice order.

    Panel f defaults to pure bidirectional OT on the original states. Preprocessing
    is opt-in for multiple slices. A single slice keeps its spatial readout.
    Set local_contrast in [0, 1] to emphasize coherent small structures on
    a single slice before PCA. Zero (default) skips this step entirely.
    """
    n = len(zs)
    it = c.get("filter", 1 if n == 1 else 0)
    if it:
        zs = [
            smooth(x, operator(s.coords, c.get("k", 6)), it, c.get("alpha", 0.68))
            for x, s in zip(zs, views)
        ]
    scale = c.get("scale_batch", 0)
    if n > 1 and scale:
        zs = [standardize(x, scale) for x in zs]
    z = torch.cat(zs)
    if n == 1 and c.get("local_contrast", 0.0):
        z = _local_contrast(z, views[0].coords, c["local_contrast"])
    if c.get("components", 0):
        z = project(z, c["components"], c.get("power", 0.15))
    if c.get("row_norm", 0.0):
        z = z / z.norm(dim=1, keepdim=True).clamp_min(0.05).pow(c["row_norm"])
    if n > 1:
        states = z.split([len(x) for x in zs])
        return _align_slices(states, c.get("eps", 0.16), c.get("mass", 1.0))
    if c.get("coherence", 0):
        z = coherent(z, views, c["coherence"])
    if c.get("context"):
        z = preserve_edges(z, views, **c["context"])
    return z
