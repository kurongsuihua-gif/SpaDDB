"""SpaDDB core. Slice rows are sites, columns are selected molecular features."""

from dataclasses import dataclass
from typing import NamedTuple
import torch
from torch import Tensor, nn

from .bridge import Path, Bridge
from .encoders import (
    MolecularEncoder, SpatialEncoder, AnchoredMolecular, AnchoredSpatial, spatial_graph,
)
from .fusion import Fusion, AnchoredFusion
from .alignment import readout


@dataclass
class Slice:
    coords: Tensor
    values: dict[str, Tensor]  # measured assays only, registered to the same rows


class Reconstruction(NamedTuple):
    latent: Tensor
    profiles: Tensor


@dataclass
class Integrated:
    shared: Tensor
    latents: dict[str, Tensor]  # native encodings of measured assays only
    profiles: dict[str, Tensor]
    generated: set[str]
    returned: dict[str, Tensor]  # actual inputs to the two assay decoders


class Assay(nn.Module):
    """Assay-specific encoders, decoder and three direction tags for one bridge."""

    def __init__(self, features, dim, heads, neighbors):
        super().__init__()
        self.molecular = MolecularEncoder(features, dim, heads)
        self.spatial = SpatialEncoder(features, dim, heads, neighbors)
        self.decoder = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, features)
        )
        self.directions = nn.Parameter(torch.randn(3, dim) / dim**0.5)

    def within(self, y, coords, hide_sites=None, hide_features=None, *, graph=None):
        mol = y if hide_sites is None else y.masked_fill(hide_sites[:, None], 0)
        space = y if hide_features is None else y.masked_fill(hide_features[None, :], 0)
        return Path(
            self.molecular(mol),
            self.spatial(space, coords, graph=graph),
            self.directions[0],
            coords,
        )

    def regional(self, y, coords, observed, *, graph=None):
        visible = y.masked_fill(~observed[:, None], 0)
        memory = self.spatial(visible, coords, graph=graph)[observed]
        return Path(self.molecular(visible), memory, self.directions[0], coords, observed)

    def to_shared(self, source):
        return Path(source, source, self.directions[1])

    def from_shared(self, shared, source):
        return Path(shared, source, self.directions[2], returning=True)


class SpaDDB(nn.Module):
    """One or two named assays. Name order fixes the orientation of paired attention."""

    def __init__(self, config, anchors):
        """Attach fitted bases, residual attention and the shared conditional bridge."""
        super().__init__()
        sizes = {name: w.size(0) for name, w in anchors.items()}
        if len(sizes) not in (1, 2):
            raise ValueError("Supply one assay or a registered pair")
        dim = config.get("dim", 16)
        steps = config.get("steps", 3)
        heads = config.get("heads", 4)
        groups = config.get("groups", 4)
        sigma = config.get("sigma", 0.4)
        neighbors = config.get("neighbors", 8)
        self.config = dict(
            features=sizes, dim=dim, heads=heads, groups=groups, neighbors=neighbors,
            steps=steps, sigma=sigma,
            spatial_scale=float(config.get("spatial_scale", 1.0)),
            region_match=float(config.get("region_match", 0.0)),
            cue_pull=float(config.get("cue_pull", 0.0)),
        )
        self.names = tuple(sizes)
        # Keep the seeded initialization order of the bridge, assays and fusion.
        self.bridge = Bridge(
            dim, heads, groups, steps, sigma,
            strength=config.get("value", 0.70),
            weight=config.get("bridge_weight", 0.35),
            cue_pull=self.config["cue_pull"],
        )
        self.assays = nn.ModuleDict(
            {name: Assay(size, dim, heads, neighbors) for name, size in sizes.items()}
        )
        if len(sizes) == 2:
            fusion = Fusion(dim, heads, groups)
            self.config["group_bias"] = float(config.get("group_bias", 2.0))
            fusion.group_bias.fill_diagonal_(self.config["group_bias"])
            self.fusion = AnchoredFusion(
                fusion, config.get("rna_weight", 0.5), config.get("fusion_weight", 0.20)
            )

        residual = config.get("residual", 0.2)
        for m, module in self.assays.items():
            proj = anchors[m]
            module.molecular = AnchoredMolecular(module.molecular, proj, residual)
            module.spatial = AnchoredSpatial(
                module.spatial,
                proj,
                residual,
                config.get("smooth", 2),
                config.get("spatial", 0.75),
                config.get("edge"),
            )

    def other(self, name):
        a, b = self.names
        return b if name == a else a

    def encode(self, name, y, coords, *, graph=None):
        return self.bridge(self.assays[name].within(y, coords, graph=graph))

    @torch.no_grad()
    def warm_decoders(self, views, ridge, *, extra=None):
        """Fit each decoder on measured rows, optionally adding extra[assay] = (states, rows)."""
        for m, assay in self.assays.items():
            states, rows = [], []
            for s in views:
                if m in s.values:
                    y = s.values[m]
                    states.append(self.encode(m, y, s.coords))
                    rows.append(y)
            if extra is not None and m in extra:
                h, y = extra[m]
                states.append(h)
                rows.append(y)
            if not states:
                continue

            h = torch.cat(states).double()
            y = torch.cat(rows).double()
            hmean, ymean = h.mean(0), y.mean(0)
            h.sub_(hmean)
            y.sub_(ymean)
            gram = h.T @ h
            gram.diagonal().add_((ridge * gram.diagonal().mean()).clamp_min(1e-6))
            coef = torch.linalg.solve(gram, h.T @ y)

            # GELU(h) - GELU(-h) = h. Both layers remain free to learn.
            first, _, last = assay.decoder
            eye = torch.eye(h.size(1), device=h.device, dtype=h.dtype)
            first.weight.copy_(torch.cat((eye, -eye)))
            first.bias.zero_()
            last.weight.copy_(torch.cat((coef.T, -coef.T), dim=1))
            last.bias.copy_(ymean - hmean @ coef)

    @torch.no_grad()
    def refit_region_decoder(self, target, states, y, cfg):
        """Refit only the target decoder's last layer on masked bridge states from measured sites."""
        ridge = float(cfg.get("gap_refit", 0.0))
        if ridge <= 0 or len(states) < 2:
            return
        first, gelu, last = self.assays[target].decoder
        h = gelu(first(states)).double()
        y = y.double()
        hmean, ymean = h.mean(0), y.mean(0)
        h, y = h - hmean, y - ymean
        gram = h.T @ h
        system = gram.clone()
        system.diagonal().add_((ridge * gram.diagonal().mean()).clamp_min(1e-6))
        coef = torch.linalg.solve(system, h.T @ y)

        spread = max(0.0, min(float(cfg.get("gap_spread", 0.0)), 1.0))
        if spread:
            # Use the unpenalized Gram to compute fitted variance without forming profiles.
            fitted_var = ((coef * (gram @ coef)).sum(0) / len(h)).clamp_min(0)
            sd = y.std(0, correction=0)
            # Half trust at 5% of measured SD. Rare expression further attenuates the gain.
            stabilized = fitted_var + (0.05 * sd).square() + 1e-12
            trust = fitted_var / stabilized
            support = (2 * y.abs().mean(0) / sd.clamp_min(1e-6)).clamp(max=1)
            gain = (sd / stabilized.sqrt()).clamp_min(1).pow(spread).clamp_max(4)
            extra = trust * support * (gain - 1)
            budget = float(cfg.get("gap_budget", 0.0))
            raw_scale = cfg.get("_target_spread")
            if budget > 0 and raw_scale is not None:
                # Only the SD added above the ridge fit counts toward each gene's raw-unit budget.
                cap = budget * (sd * raw_scale).square().mean().sqrt()
                fitted_sd = fitted_var.sqrt() * raw_scale
                headroom = cap / fitted_sd.clamp_min(1e-12)
                extra = torch.minimum(extra, headroom)
            coef.mul_(1 + extra)

        last.weight.copy_(coef.T)
        last.bias.copy_(ymean - hmean @ coef)

    def single(self, name, y, coords, hide_sites=None, hide_features=None) -> Reconstruction:
        """d. Both masked views originate from the same input matrix."""
        assay = self.assays[name]
        x = self.bridge(assay.within(y, coords, hide_sites, hide_features))
        return Reconstruction(x, assay.decoder(x))

    def _encode_measured(self, values, coords, graph=None):
        if graph is None:
            graph = spatial_graph(coords, self.config["neighbors"])
        return {m: self.encode(m, x, coords, graph=graph) for m, x in values.items()}

    def encode_pair(self, values, coords, *, graph=None):
        xs = self._encode_measured(values, coords, graph)
        a, b = self.names
        return self.fusion(xs[a], xs[b]), xs

    def decode_shared(self, shared, latents, *, targets=None):
        """Return Integrated, or (Integrated, endpoint losses) when given targets.

        A pair conditions each return on the opposite measured assay. A singleton
        supplies its only measured latent to both paths, including its own return.
        """
        returned, losses = {}, {}
        for m in self.names:
            source = latents[self.other(m)] if len(latents) == 2 else next(iter(latents.values()))
            path = self.assays[m].from_shared(shared, source)
            if targets is None:
                returned[m] = self.bridge(path)
            else:
                returned[m], losses[m] = self.bridge.supervised(path, targets[m])
        profiles = {m: self.assays[m].decoder(returned[m]) for m in self.names}
        result = Integrated(shared, latents, profiles, set(self.names) - latents.keys(), returned)
        return result if targets is None else (result, losses)

    def paired(self, values, coords, *, graph=None) -> Integrated:
        """e. Fuse registered measurements and reconstruct both assays via their returns."""
        shared, xs = self.encode_pair(values, coords, graph=graph)
        return self.decode_shared(shared, xs)

    def _mosaic_states(self, slices):
        """Pool paired sites for one fusion call and predict Z from each singleton."""
        a, b = self.names
        states = [self._encode_measured(s.values, s.coords) for s in slices]
        paired = [x for x in states if len(x) == 2]
        if paired:
            z = self.fusion(torch.cat([x[a] for x in paired]), torch.cat([x[b] for x in paired]))
            paired_z = iter(z.split([len(x[a]) for x in paired]))
        for xs in states:
            if len(xs) == 2:
                shared = next(paired_z)
            else:
                ((m, source),) = xs.items()
                shared = self.bridge(self.assays[m].to_shared(source))
            yield shared, xs

    def mosaic(self, slices: list[Slice]) -> list[Integrated]:
        """h. Decode both assays for every slice, preserving measured and generated labels."""
        return [self.decode_shared(z, xs) for z, xs in self._mosaic_states(slices)]

    def forward(self, data: Slice):
        """Reconstruct the measured assays with single (d) or paired (e).

        For a missing assay (h), call net.mosaic(slices) for both profiles
        or predict_transfer(net, data) for the missing profile alone.
        """
        values = data.values
        if len(values) == 2:
            return self.paired(values, data.coords)
        ((name, y),) = values.items()
        return self.single(name, y, data.coords)

    @torch.no_grad()
    def embedding(self, views, options, *, assay=None):
        """For a dual model, concatenate shared Z in slice order by default (h).

        Options apply only to single-slice readout or alignment of a named
        assay (f), which is implicit for a one-assay model.
        """
        self.eval()
        if assay is None and len(self.names) == 2:
            states = [z for z, _ in self._mosaic_states(views)]
            if len(states) > 1:
                return torch.cat(states)
        else:
            name = self.names[0] if assay is None else assay
            if name not in self.assays or any(name not in v.values for v in views):
                raise ValueError(f"Assay {name!r} must be fitted and measured in every slice.")
            states = [self.encode(name, v.values[name], v.coords) for v in views]
        return readout(states, views, options)
