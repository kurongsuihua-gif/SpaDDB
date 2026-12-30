"""Panel g. One masked target path for the observed sites and the gap."""

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor
from torch.nn.functional import mse_loss as mse

from .encoders import spatial_graph
from .geometry import canonical_axes, fit_bases, operator, smooth
from .model import Slice, SpaDDB


def _inputs(coords, observed, measured, context, context_observed):
    n = len(coords)
    for mask in (observed, context_observed):
        if mask is not None and (
            mask.dtype != torch.bool or mask.shape != (n,) or mask.device != coords.device
        ):
            raise ValueError("Use one Boolean per site on the coordinates' device.")
    if measured.ndim != 2 or not 0 < len(measured) < n or len(measured) != int(observed.sum()):
        raise ValueError("Pass only observed target rows in mask order and leave at least one gap.")
    if context is None:
        if context_observed is not None:
            raise ValueError("A context mask requires measured context rows.")
        return None, None

    if context_observed is None:
        if len(context) != n:
            raise ValueError("A partial context matrix needs a context mask.")
        return context, torch.ones_like(observed)
    # Exclude unavailable rows before any statistics or encoding.
    if len(context) == n:
        if not context_observed.all():
            context = context[context_observed]
    elif len(context) != int(context_observed.sum()):
        raise ValueError("Provide all context rows or only the rows indicated by context_observed.")
    return context, context_observed


def _path(network, target, coords, observed, measured, context, available, graph=None):
    visible = measured.new_zeros(len(coords), measured.size(1))
    visible[observed] = measured
    path = network.assays[target].regional(visible, coords, observed, graph=graph)
    path.spatial_scale = network.config.get("spatial_scale", 1.0)
    path.region_match = network.config.get("region_match", 0.0)
    if context is None:
        return path
    j = ~observed & available
    if j.any():
        source = network.other(target)
        # Predicted Z conditions the target bridge only at J = H intersect O_source.
        # A fully paired batch has the same coordinate graph in both assays.
        source_graph = graph if len(context) == len(coords) else None
        native = network.encode(source, context, coords[available], graph=source_graph)
        cue = network.bridge(network.assays[source].to_shared(native[~observed[available]]))
        path.cue = cue.new_zeros(len(coords), cue.size(1))
        path.cue[j] = cue
        path.cue_mask = j
    return path


@torch.no_grad()
def _gap_calibration(network, target, xy, y, paired_x, overlap):
    """Hold out each occupied 3 x 3 tile of O once, restoring bridge endpoints to row order."""
    offset = xy - xy.amin(0)
    extent = offset.amax(0)
    bins = (offset / extent.masked_fill(extent == 0, 1) * 3).long().clamp_max(2)
    ids = 3 * bins[:, 0] + bins[:, 1]
    tiles = ids.unique()
    if len(tiles) < 2:
        return None
    graph = spatial_graph(xy, network.config["neighbors"])
    states = y.new_empty(len(y), network.config["dim"])
    for i in tiles:
        tile = ids == i
        visible = ~tile
        path = _path(network, target, xy, visible, y[visible], paired_x, overlap, graph)
        states[tile] = network.bridge(path)[tile]
    return {target: (states, y)}


@torch.no_grad()
def predict_region(
    network: SpaDDB,
    coords,
    observed,
    measured,
    *,
    target="target",
    context=None,
    context_observed=None,
) -> Tensor:
    """Use a fitted network in model units. Return rows in coords[~observed] order.

    The measured matrix contains only target rows at O. The other assay may
    cover all sites or just context_observed, in that mask's row order. Fit the
    network and its preprocessing without the withheld target measurements.
    """
    x, available = _inputs(coords, observed, measured, context, context_observed)
    path = _path(network, target, coords, observed, measured, x, available)
    latent = network.bridge(path)
    return network.assays[target].decoder(latent[~observed])


def _block_order(sites, centers, count):
    """Grow a square on distinct measured sites. Prefer dense windows to clipped edges."""
    candidates = centers[torch.randint(len(centers), (8,), device=sites.device)]
    offsets = (sites[None] - candidates[:, None]).float()
    d = offsets.abs().amax(-1)
    pitch = d.masked_fill(d == 0, torch.inf).amin(1)
    # Break opposite-edge ties on a grid so 30**2 sites form a complete 30 x 30 box.
    radius = (offsets - 0.25 * pitch[:, None, None]).abs().amax(-1)
    radii, order = radius.sort(dim=1, stable=True)
    return order[radii[:, count - 1].argmin()]


def _gap_moments(pred, truth, structure, variance):
    """Per-gene spatial moments inside a simulated gap, without a gene-by-gene matrix."""
    p, t = pred.float(), truth.detach().float()
    vp, vt = p.var(0, correction=0), t.var(0, correction=0)
    floor = 0.01 * vt.mean().clamp_min(0.01)
    denom = vp + vt + 2 * floor
    # Var(p - t) = Var(p) + Var(t) - 2 Cov(p, t). MSE still anchors the means.
    loss = 0.0
    if structure:
        loss = structure * (p - t).var(0, correction=0) / denom
    if variance:
        delta = (vp + floor).sqrt() - (vt + floor).sqrt()
        loss = loss + variance * delta.square() / denom
    # Constant targets have no spatial structure. Fade out nearly constant genes.
    return (loss * (vt / (vt + floor))).mean()


def regional_loss(
    network, target, coords, observed, y, *, context=None, context_observed=None, graph=None,
    gap_recon_weight=1.0,
):
    """Simulate a gap inside a measured batch. The complete target only supervises."""
    return _regional_loss(
        network, target, coords, observed, y, context=context, context_observed=context_observed,
        graph=graph, gap_recon_weight=gap_recon_weight,
    )


def _regional_loss(
    network, target, coords, observed, y, *, context, context_observed, graph,
    gap_recon_weight, structure=0.0, variance=0.0,
):
    measured = y[observed]
    x, available = _inputs(coords, observed, measured, context, context_observed)
    if graph is None:
        graph = spatial_graph(coords, network.config["neighbors"])
    path = _path(network, target, coords, observed, measured, x, available, graph)
    assay = network.assays[target]
    with torch.no_grad():
        teacher = assay.spatial(y, coords, graph=graph)
    latent, endpoint = network.bridge.supervised(path, teacher)
    profiles = assay.decoder(latent)
    visible = mse(profiles[observed], measured)
    pred, truth = profiles[~observed], y[~observed]
    gap = mse(pred, truth)
    if (structure or variance) and len(pred) > 1:
        gap = gap + _gap_moments(pred, truth, structure, variance)
    return (endpoint + visible + gap_recon_weight * gap) / (2 + gap_recon_weight)


def _learn(network, target, xy, y, context, available, cfg):
    """All rows here belong to the real measured target support."""
    from .training import _paired_terms

    sites, location = torch.unique(xy, dim=0, sorted=True, return_inverse=True)
    size = min(len(sites), int(cfg.get("batch", 600)))
    steps = int(cfg.get("updates", 60))
    if size < 2 or steps < 1:
        raise ValueError("Use at least two measured training sites and one update.")
    block_sites = int(cfg.get("gap_block_sites", 0))
    block_every = int(cfg.get("gap_block_every", 2))
    block_batch = min(len(sites), int(cfg.get("gap_block_batch", len(sites))))
    if block_sites < 0 or (block_sites and (block_every < 1 or block_sites >= block_batch)):
        raise ValueError(
            "Use a nonnegative gap_block_sites below the available block batch "
            "and a positive gap_block_every."
        )
    structure = float(cfg.get("gap_structure_weight", 0.0))
    variance = float(cfg.get("gap_variance_weight", 0.0))
    if not all(isfinite(w) and w >= 0 for w in (structure, variance)):
        raise ValueError("Gap moment weights must be finite and nonnegative.")
    full_graph = None
    if block_sites and block_every <= steps and block_batch == len(sites):
        full_graph = spatial_graph(xy, network.config["neighbors"])

    opt = torch.optim.AdamW(network.parameters(), lr=cfg.get("lr", 0.002))
    history = []
    small = cfg.get("gap_small_fraction", 0.10)
    large = cfg.get("gap_large_fraction", 0.35)
    gaps = [min(size - 1, max(1, int(size * fraction))) for fraction in (small, large)]
    pair_weight = cfg.get("gap_pair_weight", 0.35)
    drop_every = int(cfg.get("gap_drop_every", 0))
    recon_weight = cfg.get("gap_recon_weight", 2.0)
    ranks = torch.arange(len(sites), device=xy.device)
    position = torch.empty_like(ranks)
    paired_sites = sites
    if context is not None:
        source = network.other(target)
        paired_sites = sites[torch.unique(location[available])]
        aligned = context
        if len(context) != len(y):
            aligned = context.new_zeros(len(y), context.size(1))
            aligned[available] = context

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        # Keep the original four-step center schedule, including on block updates.
        paired_center = step % 4 in (1, 2)
        centers = paired_sites if paired_center else sites
        block = block_sites > 0 and (step + 1) % block_every == 0
        if block:
            gap_size, window = block_sites, block_batch
            order = _block_order(sites, centers, gap_size)
        else:
            gap_size, window = gaps[step % 2], size
            center = centers[torch.randint(len(centers), (1,), device=xy.device)]
            order = (sites - center).square().sum(1).argsort(stable=True)
        position[order] = ranks
        row_rank = position[location]
        ids = torch.where(row_rank < window)[0]
        full = block and full_graph is not None
        local_rank = row_rank[ids]
        keep = local_rank >= gap_size
        mask = x = None
        if context is not None:
            mask = available if full else available[ids]
            x = context if full else aligned[ids]
            # Only the original unrestricted windows may reserve a paired site.
            # Preserve the entire compact gap, even with sparse overlap.
            if not block and pair_weight and not paired_center and len(paired_sites) <= gap_size:
                outer = row_rank[available].max()
                if outer < gap_size:
                    keep = (local_rank != 1) if gap_size == 1 else keep | (local_rank == outer)
        drop_context = context is not None and drop_every > 0 and (step + 1) % drop_every == 0
        loss = _regional_loss(
            network, target, xy if full else xy[ids], keep, y if full else y[ids],
            context=None if drop_context else x,
            context_observed=None if drop_context else mask,
            graph=full_graph if full else None,
            gap_recon_weight=recon_weight, structure=structure, variance=variance,
        )
        if context is not None and pair_weight:
            pair = ids[keep & mask]
            if not len(pair):
                # Sparse overlap: take an independent measured pair batch outside
                # this window. Never expose a site inside the simulated gap.
                outside = torch.where(available & (row_rank >= window))[0]
                pair = outside[row_rank[outside].argsort(stable=True)[:size]]
            if len(pair):
                if block:
                    # Release the regional graph before the independent paired passes.
                    # Accumulate both gradients before the single clip and optimizer step.
                    loss.backward()
                    loss = loss.detach()
                    if len(pair) > size:
                        pair = pair[row_rank[pair].argsort(stable=True)[:size]]
                values = {target: y[pair], source: aligned[pair]}
                terms = {}
                _paired_terms(network, values, xy[pair], None, terms, cfg)
                loss = loss + pair_weight * torch.stack(list(terms.values())).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 3.0)
        opt.step()
        history.append(loss.detach())
    return torch.stack(history).cpu().tolist()


@dataclass
class RegionResult:
    network: SpaDDB
    prediction: Tensor
    losses: list[float]


def fit_region(
    coords,
    observed,
    measured,
    cfg=None,
    *,
    target="target",
    context=None,
    context_observed=None,
    source="source",
) -> RegionResult:
    """Fit on target O and predict H in measured feature units.

    Without auxiliary measurements in H, training is single-modality.
    Otherwise, only paired rows in O fit the auxiliary assay and shared routes.
    If only the gap has auxiliary data, use predict_region with a fitted pair.
    Set correlated=True in cfg to align the PCA bases by regularized CCA
    when at least two measured pairs are available. The default is False.
    cca_smooth (0) smooths both projections on the overlap graph before CCA.
    A positive decoder_init sets the ridge penalty for assay decoder initialization.
    With gap_init=True (default False), also calibrate the target decoder on
    simulated gaps within O so it sees the bridge states used for imputation.

    Alternate gap_small_fraction (0.10) and gap_large_fraction (0.35) of
    distinct batch sites. gap_recon_weight (2.0) weights their reconstruction
    relative to visible reconstruction and endpoint supervision (1.0 each).
    gap_pair_weight (0.35) scales the additional visible-pair loss.
    Set gap_drop_every to a positive integer n to omit auxiliary measurements
    only from the simulated gap loss every nth update (default 0 disables this).
    spatial_scale (1.0, zero disables it) applies in both fitting and prediction.

    Set gap_block_sites to hide a compact square of that many distinct measured
    sites every gap_block_every updates (default 2). gap_block_batch caps total
    support on those steps (default all measured sites). Paired batches on those
    steps stay capped at batch. Nonnegative gap_structure_weight and
    gap_variance_weight add normalized covariance and spread penalties to the
    simulated gap MSE. With at least 100 measured target rows, a positive
    gap_refit sets the ridge penalty for refitting the target decoder's last
    layer on cross-masked bridge endpoints after training.
    Block masking, moment penalties and refitting default off.
    """
    cfg = {"dim": 16, "scale": 0.65, **(cfg or {})}
    context, available = _inputs(coords, observed, measured, context, context_observed)
    if len(measured) < 2:
        raise ValueError("Fitting a regional PCA requires at least two measured target sites.")

    def standardize(data, power):
        center = data.mean(0)
        spread = data.std(0, correction=0).clamp_min(0.02).pow(power)
        return ((data - center) / spread).clamp(-8, 8), center, spread

    y, center, spread = standardize(measured, cfg["scale"])
    xy = coords[observed]
    views = [Slice(xy, {target: y})]
    names = [target]
    overlap = paired_x = None
    refit = cfg.get("gap_refit", 0) > 0 and len(y) >= 100
    if context is not None and len(context) < len(coords) and not available[~observed].any():
        context = available = None
    if context is not None:
        if target == source:
            raise ValueError("Use distinct names for the target and its context.")
        overlap = available[observed]
        if not overlap.any():
            raise ValueError("No paired sites for fitting. Use predict_region with a fitted pair.")
        power = cfg.get("source", {}).get("scale", cfg["scale"])
        paired_x, mu, sd = standardize(context[observed[available]], power)
        views.append(Slice(xy[overlap], {source: paired_x}))
        names.append(source)
        names.sort(key=lambda m: m != "rna")

    bases = fit_bases(views, names, {**cfg, "match": False})
    if cfg.get("correlated", False) and paired_x is not None and len(paired_x) >= 2:
        a = paired_x @ bases[source]
        b = y[overlap] @ bases[target]
        steps = int(cfg.get("cca_smooth", 0))
        if steps > 0:
            op = operator(xy[overlap])
            a, b = smooth(a, op, steps), smooth(b, op, steps)
        left, right = canonical_axes(a - a.mean(0), b - b.mean(0), cfg)
        bases[source] = bases[source] @ left
        bases[target] = bases[target] @ right

    network = SpaDDB(cfg, bases).to(y.device)
    if cfg.get("align_values", False):
        with torch.no_grad():
            attn = network.bridge.read_visible
            value = attn.in_proj_weight[2 * attn.embed_dim:]
            out = attn.out_proj.weight
            aligned = (network.bridge.endpoint[-1].weight @ (out - out.mean(dim=0, keepdim=True))).T
            norm = aligned.norm()
            if norm > 0:
                value.copy_(aligned * (value.norm() / norm))
    if cfg.get("decoder_init", 0) > 0:
        extra = None
        if cfg.get("gap_init", False):
            extra = _gap_calibration(network, target, xy, y, paired_x, overlap)
        network.warm_decoders(views, cfg["decoder_init"], extra=extra)
    losses = _learn(network, target, xy, y, paired_x, overlap, cfg)
    if refit:
        network.eval()
        with torch.no_grad():
            extra = _gap_calibration(network, target, xy, y, paired_x, overlap)
            if extra is not None:
                network.refit_region_decoder(
                    target, extra[target][0], y, {**cfg, "_target_spread": spread}
                )
    if context is not None:
        context = ((context - mu) / sd).clamp(-8, 8)
    pred = predict_region(
        network.eval(),
        coords,
        observed,
        y,
        target=target,
        context=context,
        context_observed=available,
    )
    return RegionResult(network, pred * spread + center, losses)
