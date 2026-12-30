"""Integrate P22 RNA and ATAC gene scores and evaluate spatial domains.

Save the archive next to this script without extracting it:
https://github.com/kurongsuihua-gif/SpaDDB/releases/download/p22-v1/P22.zip

Run from the repository root on a CUDA GPU:
    python examples/example_integration.py

Requires Python 3.10+, PyTorch 2.7+, NumPy, SciPy, pandas, scikit-learn,
Matplotlib, AnnData, scanpy==1.11.5, igraph==0.11.9, umap-learn==0.5.9.post2
and pynndescent==0.5.13. Use --data to override the archive location.
Results go to a new directory under examples/results/ unless --out is set.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Set thread counts and the CUDA workspace before loading numeric libraries.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["NUMBA_NUM_THREADS"] = "2"

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from spaddb import Slice, fit_domains
from spaddb.geometry import operator

LEIDEN_SEED = 0  # Independent of the training seed.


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


def seed_cuda(seed):
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("This example requires a CUDA GPU.")
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load_p22(path, cfg):
    """Load both sparse assays in the same order as the spot IDs."""
    with np.load(path, allow_pickle=False) as data:
        spots, coords = data["spot_ids"], data["coords"]

        def matrix(name):
            arrays = tuple(data[f"{name}_{key}"] for key in ("data", "indices", "indptr"))
            shape = (len(spots), len(data[f"{name}_features"]))
            return sp.csr_matrix(arrays, shape=shape, dtype=np.float32)

        rna, atac = matrix("rna"), matrix("genescore")

    sample = paired_input(coords, rna, atac, cfg=cfg)
    pair = Slice(sample.coords.cuda(), {m: x.cuda() for m, x in sample.values.items()})
    return pair, spots, sample.coords.numpy()


def leiden_k(matrix: np.ndarray, k: int, n_neighbors: int):
    """Find a Leiden partition near k domains, breaking ties by lower resolution."""
    import anndata
    import scanpy as sc

    holder = anndata.AnnData(obs=pd.DataFrame(index=[str(i) for i in range(matrix.shape[0])]))
    holder.obsm["X_eval"] = np.ascontiguousarray(matrix, dtype=np.float32)
    sc.pp.neighbors(holder, n_neighbors=n_neighbors, use_rep="X_eval", random_state=LEIDEN_SEED)
    tried = {}

    def count(resolution: float) -> int:
        if resolution not in tried:
            sc.tl.leiden(holder, resolution=resolution, random_state=LEIDEN_SEED, flavor="igraph",
                         n_iterations=-1, directed=False, key_added="bench_leiden")
            labels = holder.obs["bench_leiden"].astype(int).to_numpy()
            tried[resolution] = (labels, len(np.unique(labels)))
        return tried[resolution][1]

    resolution = 1.0
    if count(resolution) < k:
        while count(resolution) < k and resolution < 64:
            resolution *= 2
        low, high = resolution / 2, resolution
    else:
        while count(resolution) > k and resolution > 1e-6:
            resolution /= 2
        low, high = resolution, resolution * 2
    for _ in range(40):
        if k in (count(low), count(high)) or high - low < 1e-4 * high:
            break
        middle = (low + high) / 2
        if count(middle) < k:
            low = middle
        elif count(middle) > k:
            high = middle
        else:
            break
    best = min(tried, key=lambda r: (abs(tried[r][1] - k), r))
    return tried[best][0], float(best)


def scores(truth: np.ndarray, pred: np.ndarray) -> dict:
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    keep = truth != "nan"
    if not keep.any():
        return {"ARI": np.nan, "NMI": np.nan, "n_scored": 0}
    return {"ARI": adjusted_rand_score(truth[keep], pred[keep]),
            "NMI": normalized_mutual_info_score(truth[keep], pred[keep]), "n_scored": int(keep.sum())}


def region_f1(truth, pred) -> dict:
    """Match by maximum overlap. Unmatched reference domains score zero."""
    from scipy.optimize import linear_sum_assignment

    truth = np.asarray(truth).astype(str)
    pred = np.asarray(pred).astype(str)
    keep = truth != "nan"
    regions, ti = np.unique(truth[keep], return_inverse=True)
    clusters, pi = np.unique(pred[keep], return_inverse=True)
    table = np.zeros((len(regions), len(clusters)))
    np.add.at(table, (ti, pi), 1)
    rows, cols = linear_sum_assignment(-table)
    f1 = {str(r): 0.0 for r in regions}
    for i, j in zip(rows, cols):
        tp = table[i, j]
        if tp == 0:
            continue
        precision, recall = tp / table[:, j].sum(), tp / table[i].sum()
        f1[str(regions[i])] = float(2 * precision * recall / (precision + recall))
    return f1


def evaluate(path, domains):
    """Load annotations after clustering and average F1 over reference domains."""
    with np.load(path, allow_pickle=False) as data:
        truth = data["reference_labels"].astype(str)
    missing = np.isin(np.char.lower(np.char.strip(truth)), ["nan", "", "none", "na", "null"])
    truth = np.where(missing, "nan", truth)
    metrics = scores(truth, domains.astype(str))
    per_region = region_f1(truth, domains)
    metrics["Macro-F1"] = float(np.mean(list(per_region.values()))) if per_region else np.nan
    return metrics


def plot_domains(coords, domains, path):
    """Plot the domain IDs saved in the CSV at the original coordinates."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(6.2, 5.3))
    ax = fig.subplots()
    for domain in np.unique(domains):
        xy = coords[domains == domain]
        ax.scatter(*xy.T, s=5, linewidths=0, label=str(domain))
    ax.set(aspect="equal", title="P22    SpaDDB spatial domains")
    ax.invert_yaxis()
    ax.axis("off")
    ax.legend(
        title="Domain", loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, markerscale=2
    )
    fig.savefig(path, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description="SpaDDB P22 integration and spatial domain evaluation")
    parser.add_argument("--data", type=Path, default=HERE / "P22.zip", help="P22 zip archive")
    parser.add_argument("--out", type=Path, help="new output directory")
    parser.add_argument("--seed", type=int, default=119, help="training seed (default 119)")
    args = parser.parse_args()
    seed_cuda(args.seed)
    out = args.out or HERE / "results" / datetime.now().strftime("%Y%m%d-%H%M%S_P22_integration")
    out.mkdir(parents=True, exist_ok=False)

    cfg, options = paired_config()
    pair, spots, coords = load_p22(args.data, cfg)
    print(f"P22  {len(spots)} spots  {cfg['updates']} updates  {torch.cuda.get_device_name()}", flush=True)
    model, views, losses = fit_domains([pair], cfg)
    embedding = model.embedding(views, options).cpu().numpy()
    np.savez_compressed(out / "embedding.npz", embedding=embedding, spot_ids=spots, coords=coords)
    print(f"Embedding {embedding.shape}  final loss {losses[-1]:.5f}", flush=True)

    # Cluster the embedding directly with 15 neighbors and a target of nine domains.
    domains, resolution = leiden_k(embedding.astype("float64"), 9, 15)
    pd.DataFrame({"spot_id": spots, "domain": domains}).to_csv(out / "domains.csv", index=False)
    plot_domains(coords, domains, out / "domains.pdf")
    metrics = evaluate(args.data, domains)
    record = dict(
        seed=args.seed, model=cfg, readout=options, method="Leiden",
        resolution=resolution, n_domains=len(np.unique(domains)), **metrics,
    )
    (out / "metrics.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(
        f"ARI {metrics['ARI']:.4f}  NMI {metrics['NMI']:.4f}  "
        f"Macro-F1 {metrics['Macro-F1']:.4f}  Results {out}"
    )


if __name__ == "__main__":
    main()
