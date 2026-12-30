"""Panel h. Generate an absent assay with the same returns as paired reconstruction."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .geometry import fit_bases
from .model import Integrated, Slice, SpaDDB
from .training import train


def _assays(features, query, target=None):
    if len(features) != 2 or len(query.values) != 1:
        raise ValueError("Transfer needs two fitted assays and exactly one measured query assay.")
    ((source, x),) = query.values.items()
    if features.get(source) != x.size(1):
        raise ValueError("Use the fitted source assay and feature panel.")
    (missing,) = features.keys() - query.values.keys()
    if target is not None and target != missing:
        raise ValueError("The transfer target must be absent from the query.")
    return source, missing


@torch.no_grad()
def predict_transfer(network: SpaDDB, query: Slice, *, target=None) -> Tensor:
    """Use a fitted pair in model units. Supply only the measured query assay."""
    _, missing = _assays(network.config["features"], query, target)
    return network.mosaic([query])[0].profiles[missing]


@dataclass
class TransferResult:
    network: SpaDDB
    prediction: Tensor
    losses: list[float]
    # Both complete reconstructions are in model units. Only prediction is rescaled.
    paired: Integrated
    query: Integrated


def fit_transfer(reference: Slice, query: Slice, cfg=None) -> TransferResult:
    """Fit on a measured pair. Return the absent assay in reference feature units.

    The reference yields Z by cross-attention. The query supplies only the source
    for its predicted Z and both conditioned returns. No query rows enter fitting.
    """
    cfg = {"dim": 16, "scale": 0.5, "canonical": True, **(cfg or {})}
    features = {m: x.size(1) for m, x in reference.values.items()}
    source, target = _assays(features, query)
    names = sorted(reference.values, key=lambda m: m != "rna")

    def stats(x):
        return x.mean(0), x.std(0, correction=0).clamp_min(0.02).pow(cfg["scale"])

    def scale(x, center, spread):
        return ((x - center) / spread).clamp(-8, 8)

    factors = {m: stats(reference.values[m]) for m in names}
    pair = Slice(reference.coords, {m: scale(reference.values[m], *factors[m]) for m in names})
    # Fit paired axes at a common feasible rank, retaining the network width
    # even for small panels and short references.
    skip = cfg.get("skip_pc", 0)
    ranks = [
        min(x.shape) - (skip.get(m, 0) if isinstance(skip, dict) else skip)
        for m, x in pair.values.items()
    ]
    rank = min(cfg["dim"], *ranks)
    if rank < 1:
        raise ValueError("The selected panels must retain at least one shared axis.")
    bases = fit_bases([pair], names, {**cfg, "dim": rank})
    if rank < cfg["dim"]:
        bases = {m: torch.nn.functional.pad(b, (0, cfg["dim"] - rank)) for m, b in bases.items()}
    network = SpaDDB(cfg, bases).to(reference.coords.device)
    losses = train(network, [pair], cfg)

    x = query.values[source]
    norm = stats(x) if cfg.get("batch_center", True) and len(x) > 1 else factors[source]
    single = Slice(query.coords, {source: scale(x, *norm)})
    with torch.no_grad():
        paired, inferred = network.eval().mosaic([pair, single])
        center, spread = factors[target]
        prediction = inferred.profiles[target] * spread + center
    return TransferResult(network, prediction, losses, paired, inferred)
