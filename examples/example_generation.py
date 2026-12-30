"""Predict P22 RNA from ATAC gene scores and vice versa in a held-out region.

Save the archive next to this script without extracting it:
https://github.com/kurongsuihua-gif/SpaDDB/releases/download/p22-v1/P22.zip

Run from the repository root with Python 3.10+, CUDA PyTorch 2.7+, NumPy,
SciPy and Matplotlib:
    python examples/example_generation.py

Use --direction atac_to_rna or --direction rna_to_atac for a single direction.
Each fit starts from seed 119 and predicts 3,000 features at 900 held-out sites.
Metrics use the original target-specific SVG list after excluding genes with
no signal in the region. Plotting Pde10a or Olig1 does not change this list.
Results go to a new directory under examples/results/ unless --out is set.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import torch
from numpy.lib import format as npfmt
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spaddb import fit_region


def regional_config(target="rna"):
    """Use the P22 preset for the chosen target and a 900-site gap."""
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


def array(archive, name):
    with archive.open(name + ".npy") as f:
        return np.load(f, allow_pickle=False)


def raw_rows(archive, name, rows):
    """Read contiguous CSR runs in order. Training uses only observed target rows."""
    ptr = array(archive, name + "_indptr")
    offsets = np.r_[0, np.diff(ptr)[rows].cumsum(dtype=np.int64)]
    bounds = np.r_[0, np.flatnonzero(np.diff(rows) > 1) + 1, len(rows)]

    def take(field):
        if len(rows) == len(ptr) - 1:
            return array(archive, f"{name}_{field}")
        with archive.open(f"{name}_{field}.npy") as f:
            version = npfmt.read_magic(f)
            header = npfmt.read_array_header_1_0 if version[0] == 1 else npfmt.read_array_header_2_0
            _, _, dtype = header(f)
            base, values = f.tell(), np.empty(offsets[-1], dtype=dtype)
            for i, j in zip(bounds[:-1], bounds[1:]):
                f.seek(base + int(ptr[rows[i]]) * dtype.itemsize)
                part = values[offsets[i]:offsets[j]]
                part[:] = np.frombuffer(f.read(part.nbytes), dtype=dtype)
            return values

    shape = (len(rows), len(array(archive, name + "_features")))
    return sp.csr_matrix((take("data"), take("indices"), offsets), shape=shape, dtype=np.float32)


def normalize(x, name):
    """Normalize RNA using all genes per spot and apply log1p to both assays."""
    if name == "rna":
        totals = x.sum(axis=1).A1
        scale = np.divide(1e4, totals, out=np.zeros_like(totals), where=totals > 0)
        x = sp.diags(scale.astype(np.float32)) @ x
    x.data = np.log1p(x.data)
    return x


def aux_features(x, xy):
    """Rank by positive Moran's I times standard deviation in the original coordinates."""
    ds, ids = cKDTree(xy).query(xy, k=min(len(xy), 7))
    ds, ids = ds[:, 1:], ids[:, 1:]
    w = 1 / np.maximum(ds, np.median(ds) * 0.6 + 1e-9)
    w /= w.sum(1, keepdims=True)
    graph = sp.csr_matrix((w.astype(np.float32).ravel(), ids.ravel(),
                           np.arange(0, ids.size + 1, ids.shape[1])), shape=(len(xy),) * 2)
    mu = x.mean(0).A1
    var = np.maximum(0, x.multiply(x).mean(0).A1 - mu**2)
    keep = np.flatnonzero((var > 1e-6) & (x.getnnz(axis=0) >= max(10, len(xy) // 100)))
    moran = np.full(x.shape[1], -1, dtype=np.float32)
    for start in range(0, len(keep), 512):
        k = keep[start:start + 512]
        z = x[:, k].toarray() - mu[k]
        moran[k] = np.mean(z * (graph @ z), axis=0) / var[k]
    rank = np.maximum(moran, 0) * np.sqrt(var)
    return np.argsort(-rank, kind="stable")[:2400]


def generate(measured, cols, auxiliary, order, xy, target, source, seed):
    """Reset the seed per direction and put observed sites before hidden sites."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    y = normalize(measured, target)[:, cols].toarray()
    aux, xy = normalize(auxiliary, source)[order], xy[order]
    context = aux[:, aux_features(aux, xy)].toarray()
    d = cKDTree(xy).query(xy, k=2)[0][:, 1]
    xy = ((xy - xy.mean(0)) / np.median(d[d > 0])).astype(np.float32)
    xy, y, context = (torch.as_tensor(a, device="cuda") for a in (xy, y, context))
    observed = torch.arange(len(xy), device="cuda") < len(y)
    result = fit_region(xy, observed, y, cfg=regional_config(target), target=target,
                        source=source, context=context)
    return result.prediction.detach().cpu().numpy()


def li2022(a, b):
    """Compute per-gene PCC, SSIM and JS. All-zero predictions score 0, 0 and ln 2."""
    u, v = a - a.mean(0), b - b.mean(0)
    den = np.sqrt((u**2).sum(0) * (v**2).sum(0))
    pcc = np.divide((u * v).sum(0), den, out=np.zeros_like(den), where=den > 0)

    # Scale nonzero columns by their maxima for a unit SSIM range.
    ok = b.max(0) > 0
    x, y = a / a.max(0), np.divide(b, b.max(0), out=np.zeros_like(b), where=ok)
    mx, my, sx, sy = x.mean(0), y.mean(0), x.std(0), y.std(0)
    cov = ((x - mx) * (y - my)).mean(0)
    c1, c2 = 0.01**2, 0.03**2
    light = (2 * mx * my + c1) / (mx**2 + my**2 + c1)
    contrast = (2 * sx * sy + c2) / (sx**2 + sy**2 + c2)
    ssim = np.where(ok, light * contrast * ((cov + c2 / 2) / (sx * sy + c2 / 2)), 0.0)

    p, q = a / a.sum(0), np.divide(b, b.sum(0), out=np.zeros_like(b), where=ok)
    m = (p + q) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        kl_p = np.where(p > 0, p * np.log(p / m), 0.0).sum(0)
        kl_q = np.where(q > 0, q * np.log(q / m), 0.0).sum(0)
    return pcc, ssim, np.where(ok, (kl_p + kl_q) / 2, np.log(2))


def measure(a, prediction):
    """Clip a scoring copy. Standardize features for spot PCC only."""
    a = a.astype(np.float64)
    b = prediction.astype(np.float64).clip(0)

    def centered(x):
        z = (x - x.mean(0)) / x.std(0).clip(1e-9)
        return z - z.mean(1, keepdims=True)

    u, v = centered(a), centered(b)
    den = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    spot = (u * v).sum(1) / den.clip(1e-10)
    pcc, ssim, js = li2022(a, b)
    return dict(spot_PCC=float(spot.mean()), RMSE=float(np.mean((b - a)**2)**0.5),
                gene_PCC=float(np.median(pcc)), SSIM=float(np.median(ssim)), JS=float(np.median(js)),
                n_sites=len(a), n_features=a.shape[1])


def columns(names, query):
    index = {g: i for i, g in enumerate(names)}
    return np.array([index[g] for g in query])


def evaluate(archive, task, hidden, xy, prediction, path):
    """Read held-out targets after saving predictions and score nonzero SVGs."""
    target, genes = task["target"], np.asarray(task["svg"])
    names = array(archive, target + "_features").astype(str)
    measured = normalize(raw_rows(archive, target, hidden), target)
    truth = measured[:, columns(names, genes)].toarray()
    keep = truth.max(0) > 0
    genes, a = genes[keep], truth[:, keep]
    b = prediction[:, columns(task["features"], genes)]
    preferred, unit = ("Pde10a", "RNA (log1p CP10K)") if target == "rna" else ("Olig1", "ATAC gene score (log1p)")
    # Choose the plot gene independently from the scored SVGs.
    signal = measured[:, columns(names, [preferred])].toarray().ravel()
    estimated = prediction[:, task["features"].index(preferred)]
    lo, hi = min(signal.min(), estimated.min()), max(signal.max(), estimated.max())
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2), constrained_layout=True)
    for ax, values, label in zip(axes, (signal, estimated), ("Measured", "Predicted")):
        im = ax.scatter(*xy.T, c=values, s=52, marker="s", linewidths=0,
                        cmap="viridis", vmin=lo, vmax=hi)
        ax.set(aspect="equal", title=f"{preferred}   |   {label}")
        ax.invert_yaxis()
        ax.axis("off")
    fig.colorbar(im, ax=axes, shrink=0.8, label=unit)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return dict(**measure(a, b), plotted_gene=preferred)


def main():
    parser = argparse.ArgumentParser(description="SpaDDB P22 cross-modal generation in both directions")
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("P22.zip"))
    parser.add_argument("--seed", type=int, default=119)
    directions = ("atac_to_rna", "rna_to_atac")
    parser.add_argument("--direction", choices=("both", *directions), default="both")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / datetime.now().strftime("%Y%m%d-%H%M%S_generation"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This example requires a CUDA GPU.")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    metrics = {}
    with ZipFile(args.data) as archive:
        tasks = json.loads(archive.read("generation.json"))
        spots = array(archive, "spot_ids").astype(str)
        xy = array(archive, "coords").astype(np.float64)
        for direction in (directions if args.direction == "both" else (args.direction,)):
            task = tasks[direction]
            target, source = task["target"], task["source"]
            mask = np.isin(spots, task["spots"])
            observed, hidden = np.flatnonzero(~mask), np.flatnonzero(mask)
            assert len(hidden) == len(task["spots"]), "Mask IDs do not match the P22 spots"
            cols = columns(array(archive, target + "_features").astype(str), task["features"])
            prediction = generate(raw_rows(archive, target, observed), cols,
                                  raw_rows(archive, source, np.arange(len(spots))),
                                  np.r_[observed, hidden], xy, target, source, args.seed)
            np.savez_compressed(args.out / f"{direction}.npz", prediction=prediction,
                                spot_ids=spots[hidden], features=task["features"], coords=xy[hidden])
            scores = evaluate(archive, task, hidden, xy[hidden], prediction, args.out / f"{direction}.pdf")
            metrics[direction] = dict(seed=args.seed, target=target, source=source, **scores)
            print(direction, metrics[direction], flush=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Results {args.out}")


if __name__ == "__main__":
    main()
