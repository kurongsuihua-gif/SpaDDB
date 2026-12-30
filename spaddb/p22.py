"""P22 paired domain inputs and presets for paired and regional fits."""

import numpy as np
import scipy.sparse as sp
import torch

from .geometry import operator
from .model import Slice


def paired_config():
    """Return independent model and embedding settings for each fit."""
    model = dict(
        basis_steps=3, batch=1350, canonical=True, cca_power=0.85, cca_reg=0.5,
        clip=6, dim=32, edge=0.45, ema=0.94, exact_axes=True,
        features={"rna": 1200, "genescore": 300}, neighbors=10,
        rank={"genescore": "moran", "rna": "signal"},
        residual=0.12, rna_weight=0.65, scale=0.55, smooth=2, steps=3,
        updates=180, whiten=0, regional_weight=0.07, decoder_init=0.15,
        bridge_weight=0.24, cue_pull=0.45,
    )
    readout = dict(
        coherence=0.65, components=6, context={"hops": 1, "width": 1.3, "rate": 0.18, "k": 8},
        filter=0, power=0.15, row_norm=0.28, local_contrast=0.6,
    )
    return model, readout


def regional_config(target="rna"):
    """Return a preset for a full P22 section with about 900 contiguous missing sites.

    Use "rna" (default) for RNA or "genescore" (alias "atac") for ATAC gene
    scores. Set the random seed to 119 in the caller before fitting.

        from spaddb import fit_region, regional_config
        cfg = regional_config("genescore")
        result = fit_region(coords, observed, measured, cfg, target="genescore",
                            context=context, source="rna")
    """
    cfg = dict(
        dim=48, batch=1280, steps=3, updates=85, correlated=True,
        scale=0.95, residual=0.045, lr=0.00075, cue_pull=0.89, decoder_init=0.26,
        cca_smooth=2, basis_steps=6, cca_reg=0.55, cca_power=1.25, bridge_weight=0.12,
        value=0.85, smooth=3, gap_recon_weight=2.5, gap_init=True, align_values=True,
        gap_drop_every=0, neighbors=10, gap_structure_weight=0.12, gap_variance_weight=0.045,
        gap_block_sites=900, gap_block_batch=2300, gap_block_every=4, region_match=8,
    )
    if target == "rna":
        cfg.update(gap_refit=0.7, gap_spread=0.75, gap_budget=0.37)
    elif target in ("genescore", "atac"):
        cfg.update(gap_refit=0.25, gap_spread=0.57, gap_budget=0.19)
    else:
        raise ValueError("Use 'rna', 'genescore' or 'atac' as the target.")
    return cfg


def _select(raw, assay, graph, cfg):
    x = sp.csr_matrix(raw, dtype=np.float32)
    if assay == "rna":
        totals = x.sum(axis=1).A1
        scale = np.divide(1e4, totals, out=np.zeros_like(totals), where=totals > 0)
        x = (sp.diags(scale) @ x).tocsr()
    x.data = np.log1p(x.data)

    mu = x.mean(0).A1
    var = np.maximum(0, x.multiply(x).mean(0).A1 - mu**2)
    keep = np.flatnonzero((var > 1e-6) & (x.getnnz(axis=0) >= max(10, x.shape[0] // 100)))
    moran = np.full(x.shape[1], -1, dtype=np.float32)
    for start in range(0, len(keep), 512):
        k = keep[start : start + 512]
        z = x[:, k].toarray() - mu[k]
        moran[k] = np.mean(z * (graph @ z), axis=0) / var[k]
    scores = {
        "moran": moran, "signal": np.maximum(moran, 0) * np.sqrt(var),
        "variance": var, "dispersion": var / (mu + 0.05),
    }
    order = np.argsort(-scores[cfg["rank"][assay]], kind="stable")
    return torch.from_numpy(x[:, order[: cfg["features"][assay]]].toarray())


def paired_input(coords, rna_counts, atac_scores, cfg=None) -> Slice:
    """Select log profiles from full, row-aligned inputs using the model config."""
    if cfg is None:
        cfg, _ = paired_config()
    if sp.issparse(coords):
        coords = coords.toarray()
    xy = torch.from_numpy(np.ascontiguousarray(coords, dtype=np.float64))
    # Feature ranking always uses six neighbors, independent of model smoothing.
    ids, weights = operator(xy, k=6)
    ptr = np.arange(len(xy) + 1) * ids.shape[1]
    graph = sp.csr_matrix(
        (weights.float().numpy().ravel(), ids.numpy().ravel(), ptr), shape=(len(xy),) * 2
    )
    return Slice(xy.float(), {
        "rna": _select(rna_counts, "rna", graph, cfg),
        "genescore": _select(atac_scores, "genescore", graph, cfg),
    })
