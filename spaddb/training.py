"""Joint training for reconstruction, paired translation and regional completion."""

import torch
from torch.nn.functional import mse_loss as mse
from .model import Slice, SpaDDB
from .encoders import spatial_graph
from .geometry import fit_bases
from .regional import regional_loss


def _paired_terms(model, y, coords, graph, terms, cfg=None):
    """Supervise full-pair returns and both directions of simulated singletons."""
    cfg = cfg or {}
    paired = cfg.get("paired_weight", 1.0)
    translate = cfg.get("translation_weight", 1.0)
    own = cfg.get("own_weight", 0.25)
    shared, native = model.encode_pair(y, coords, graph=graph)
    pair, returns = model.decode_shared(shared, native, targets=native)
    cues = {}
    for m, source in native.items():
        terms[f"{m}/paired_return"] = paired * returns[m]
        terms[f"{m}/paired"] = paired * mse(pair.profiles[m], y[m])

        # Only m supplies a condition. The other measurement is a training target.
        path = model.assays[m].to_shared(source)
        predicted, loss = model.bridge.supervised(path, shared)
        terms[f"{m}/to_shared"] = translate * loss
        cues[m] = predicted
        if cfg.get("keep_shared"):
            terms[f"{m}/shared_geometry"] = (
                translate * cfg["keep_shared"] * neighborhood_loss(predicted, source)
            )
        single, losses = model.decode_shared(predicted, {m: source}, targets=native)
        for n in model.names:
            weight = translate * (own if m == n else 1.0)
            terms[f"{m}/to_{n}"] = weight * losses[n]
            terms[f"{m}/generate_{n}"] = weight * mse(single.profiles[n], y[n])
    return cues


def neighborhood_loss(z, target, temperature=0.22):
    """Distil measured local geometry, using relative similarities only."""

    def logits(x):
        x = torch.nn.functional.normalize(x - x.mean(0), dim=1)
        return (x @ x.T) / temperature

    clean = logits(target.detach())
    return torch.nn.functional.kl_div(
        logits(z).log_softmax(1), clean.softmax(1), reduction="batchmean"
    )


def spatial_terms(model, view, g, cfg):
    y, xy = view.values, view.coords
    out = {}
    if len(y) == 2:
        cues = _paired_terms(model, y, xy, g, out, cfg)
        if cfg.get("equivariance"):
            a, b = cues.values()
            out["paired/geometry"] = (
                cfg["equivariance"] * (neighborhood_loss(a, b) + neighborhood_loss(b, a)) * 0.5
            )
    for m, x in y.items():
        assay = model.assays[m]
        rate = cfg.get("drop", 0.15)
        hidden = torch.rand(len(x), device=x.device) < rate
        features = torch.rand(x.size(1), device=x.device) < rate
        p = assay.within(x, xy, hidden, features, graph=g)
        z, objective = model.bridge.supervised(p, p.memory)
        out[m + "/bridge"] = objective
        out[m + "/decode"] = mse(assay.decoder(z), x)
        ids, location, counts = g
        if ids.size(1) > 1:
            pooled = z.new_zeros(len(counts), z.size(1)).index_add_(0, location, z) / counts[:, None]
            neighbor = pooled[ids[:, 1:]].mean(1)
            out[m + "/local"] = cfg.get("graph_loss", 0.25) * (z - neighbor.detach()).square().mean()
        if cfg.get("preserve"):
            with torch.no_grad():
                teacher = assay.spatial(x, xy, graph=g)
            out[m + "/geometry"] = cfg["preserve"] * neighborhood_loss(z, teacher)
    loss = torch.stack(list(out.values())).mean()
    if len(y) == 1 and len(model.names) == 2:
        # Run both h returns, but only the measured assay supplies a target.
        ((m, x),) = y.items()
        result = model.mosaic([view])[0]
        weight = cfg.get("translation_weight", 1.0) * cfg.get("own_weight", 0.25)
        own_return = mse(result.returned[m], result.latents[m].detach())
        loss = loss + weight * 0.5 * (own_return + mse(result.profiles[m], x))
    return loss


def _regional_term(net, view, graph, target, cfg):
    """Hide a spatial patch of one measured assay, including co-located rows."""
    xy, y = view.coords, view.values
    _, location, counts = graph
    n = len(counts)
    sites = xy if n == len(xy) else torch.unique(xy, dim=0, sorted=True)
    center = sites[torch.randint(n, (1,), device=xy.device)]
    size = min(n - 1, max(1, int(n * cfg.get("regional_fraction", 0.20))))
    gap = (sites - center).square().sum(1).argsort(stable=True)[:size]
    observed = torch.ones(n, dtype=torch.bool, device=xy.device)
    observed[gap] = False
    if n != len(xy):
        observed = observed[location]

    # Never reuse the full-view encodings or fused Z as a gap condition.
    context = None
    drop = cfg.get("regional_context_drop", 0.20)
    if len(y) == 2 and torch.rand((), device="cpu").item() >= drop:
        context = y[net.other(target)]
    return regional_loss(net, target, xy, observed, y[target], context=context, graph=graph)


def train(net, views, cfg):
    """Train on measured rows only, with an independent masked forward for gaps.

    regional_weight (0.30) is the mean auxiliary weight, zero disables it.
    Every regional_every (3) visits per slice, hide regional_fraction (0.20)
    of sites and omit an available other assay with regional_context_drop (0.20).
    """
    count = int(cfg.get("updates", 100))
    weight = cfg.get("regional_weight", 0.30)
    every = int(cfg.get("regional_every", 3))
    if weight and every < 1:
        raise ValueError("Use a positive regional_every or disable with regional_weight=0.")
    if cfg.get("decoder_init", 0) > 0:
        net.warm_decoders(views, cfg["decoder_init"])
    targets = [[] for _ in views]
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.get("lr", 0.002))
    history = []
    ema = cfg.get("ema", 0.0)
    avg = []
    graphs = {}

    for step in range(count):
        visit, i = divmod(step, len(views))
        s = views[i]

        batch = cfg.get("batch", 1536)
        if len(s.coords) > batch:
            # Spatially coherent mini-batches with a different center each step.
            center = s.coords[torch.randint(len(s.coords), (1,), device=s.coords.device)]
            ids = (s.coords - center).square().sum(1).argsort(stable=True)[:batch]
            s = Slice(s.coords[ids], {m: x[ids] for m, x in s.values.items()})
            g = spatial_graph(s.coords, net.config["neighbors"])
        else:
            if i not in graphs:
                graphs[i] = spatial_graph(s.coords, net.config["neighbors"])
            g = graphs[i]
        opt.zero_grad(set_to_none=True)
        val = spatial_terms(net, s, g, cfg)
        # Schedule per slice so a stride equal to the slice count cannot skip any.
        if weight and visit % every == 0 and len(g[2]) > 1:
            if not targets[i]:
                names = tuple(s.values)
                order = torch.randperm(len(names), device="cpu").tolist()
                targets[i] = [names[j] for j in order]
            # Each measured assay is the target once per shuffled cycle.
            regional = _regional_term(net, s, g, targets[i].pop(), cfg)
            # Count only the visits left in the final, possibly shorter block.
            visits = min(every, 1 + (count - step - 1) // len(views))
            val = val + weight * visits * regional
        val.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()

        history.append(val.detach())
        if ema and step >= count // 2:
            with torch.no_grad():
                if avg:
                    for a, b in zip(avg, net.parameters()):
                        a.lerp_(b, 1.0 - ema)
                else:
                    avg = [x.detach().clone() for x in net.parameters()]
    if avg:
        with torch.no_grad():
            for a, b in zip(avg, net.parameters()):
                b.copy_(a)

    return torch.stack(history).cpu().tolist()


def fit_domains(slices, cfg):
    """Fit d/e/f/g/h. Pass measured log profiles on matching panels across slices.

    RNA (key "rna") is ordered first when present. Returned
    views contain the scaled observations used by the trained model.
    paired_weight and translation_weight scale full-pair and singleton losses.
    own_weight scales the return to the measured source for simulated and real
    singletons. Real singletons supervise only this return and its reconstruction.
    All Z-level losses, including keep_shared, use paired data only.
    The regional options in train apply to single and paired slices alike.
    """
    views = [Slice(s.coords, {}) for s in slices]
    names = list(dict.fromkeys(m for s in slices for m in s.values))
    if len(names) == 2 and not any(len(s.values) == 2 for s in slices):
        raise ValueError("Learning a shared space requires a measured pair.")
    if "rna" in names:
        names.sort(key=lambda m: m != "rna")
    for m in names:
        for raw, view in zip(slices, views):
            if m not in raw.values:
                continue
            x = raw.values[m]
            centre = x.mean(0)
            scale = x.std(0, correction=0).clamp_min(0.01) ** cfg.get("scale", 1.0)
            x = (x - centre) / scale
            if cfg.get("clip", 0):
                x = x.clamp(-cfg["clip"], cfg["clip"])
            if cfg.get("remove_depth", 0):
                library = (x > 0).float().mean(1, keepdim=True)
                library = library - library.mean()
                x = x - cfg["remove_depth"] * library * (library.T @ x) / (
                    library.square().sum().clamp_min(1e-8)
                )
            view.values[m] = x

    bases = fit_bases(views, names, cfg)
    net = SpaDDB(cfg, bases).to(views[0].coords.device)
    history = train(net, views, cfg)
    return net.eval(), views, history
