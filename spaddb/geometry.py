"""Neighborhood weights and projection bases learned from observed features."""

import numpy as np
from scipy.spatial import cKDTree
import torch


def operator(coords, k=6):
    if len(coords) == 1 or k == 0:
        # With no other neighbor, smoothing is the identity.
        ids = torch.arange(len(coords), device=coords.device)[:, None]
        return ids, coords.new_ones(ids.shape)
    xy = coords.detach().cpu().numpy()
    # Stable for a fixed input ordering, in physical coordinates.
    ds, ids = cKDTree(xy).query(xy, k=min(len(xy), k + 1))
    ids, ds = ids[:, 1:], ds[:, 1:]
    w = 1 / np.maximum(ds, np.median(ds) * 0.6 + 1.0e-9)
    w /= w.sum(1, keepdims=True)

    return (
        torch.as_tensor(ids, dtype=torch.long, device=coords.device),
        torch.as_tensor(w.astype(np.float32), dtype=coords.dtype, device=coords.device),
    )


def smooth(x, op, steps, alpha=0.6):
    j, w = op
    for _ in range(steps):
        result = []
        for ids, val in zip(j.split(1024), w.split(1024)):
            result.append((x[ids] * val[..., None]).sum(1))
        x = x.lerp(torch.cat(result), alpha)
    return x


def fit_bases(views, names, cfg):
    """Initialize one basis per modality, aligning them on paired locations only."""
    # Unsupervised principal axes, learnt once from centered measurements only.
    dim = cfg.get("dim", 16)
    pcs = {}
    for m in names:
        v = [s for s in views if m in s.values]
        arrays = [s.values[m] for s in v]
        filtered = [
            smooth(x, operator(s.coords, cfg.get("basis_k", 6)), cfg.get("basis_steps", 1))
            for x, s in zip(arrays, v)
        ]
        y = torch.cat(filtered)
        offset = cfg.get("skip_pc", 0)
        if isinstance(offset, dict):
            offset = offset.get(m, 0)
        if cfg.get("exact_axes"):
            gram = y.T @ y
            p = torch.linalg.eigh(gram.double()).eigenvectors.flip(1).to(y)
            piv = p.abs().argmax(0)
            p = p * p[piv, torch.arange(len(p), device=y.device)].sign()
        else:
            _, _, p = torch.pca_lowrank(
                y, q=min(dim + offset + 12, *y.shape), niter=4, center=False
            )
        p = p[:, offset : offset + dim]
        if p.size(1):
            st = (y @ p).std(dim=0, correction=int(len(y) > 1))
            scale = st.clamp_min(1e-5).pow(cfg.get("whiten", 0.35))
            p = p / scale
            # A constant training projection gives no usable axis for new rows.
            p.masked_fill_(st == 0, 0)
            p = p / (y @ p).square().mean().sqrt().clamp_min(1e-6)
        if p.size(1) < dim:
            p = torch.nn.functional.pad(p, (0, dim - p.size(1)))
        pcs[m] = p
    if len(pcs) > 1 and cfg.get("match", True):
        a, b = pcs
        observed = [s for s in views if len(s.values) == 2]
        if not observed:
            raise ValueError("Learning a shared space requires a measured pair.")
        xa, xb = (torch.cat([s.values[m] for s in observed]) @ pcs[m] for m in (a, b))
        both = torch.cat([xb, xa], dim=1)
        paired = torch.cat(
            [
                smooth(both[sl], operator(s.coords), 2)
                for sl, s in zip(parts([len(s.coords) for s in observed]), observed)
            ]
        )
        z, t = paired.chunk(2, 1)

        if cfg.get("canonical", False):
            left, right = canonical_axes(z, t, cfg)
            pcs[b] = pcs[b] @ left
            pcs[a] = pcs[a] @ right
        else:
            u, _, vh = torch.linalg.svd(z.T @ t)
            pcs[b] = pcs[b] @ (u @ vh)

    return pcs


def parts(lengths):
    left = 0
    for n in lengths:
        yield slice(left, left + n)
        left += n


def canonical_axes(z, t, cfg):
    """Regularized CCA transforms for two equally wide, paired score matrices."""
    def whiten(x):
        cov = x.T @ x / len(x)
        val, u = torch.linalg.eigh(cov.double())
        d = (val + cfg.get("cca_reg", 0.4) * val.mean()).clamp_min(1.0e-6).rsqrt()
        return ((u * d) @ u.T).to(x)

    w1, w2 = whiten(z), whiten(t)
    u, s, vh = torch.linalg.svd((z @ w1).T @ (t @ w2) / len(z))
    w = s.clamp_min(0.02) ** cfg.get("cca_power", 0.5)
    return (w1 @ u) * w, (w2 @ vh.T) * w
