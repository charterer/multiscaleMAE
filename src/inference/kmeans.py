"""Fit k-means and save labels at the exact requested path."""
from pathlib import Path
import argparse
import json
import hashlib
import sklearn
import numpy as np
from sklearn.cluster import KMeans


def clustering(emb_path, n_clusters, save_path, n_init=1):
    # One initialization reproduces sklearn 1.5's default for k-means++.
    # Historical analyses may use other settings; preserve their recorded values.
    embedding = np.load(emb_path, allow_pickle=False)
    if embedding.ndim != 2 or not np.isfinite(embedding).all():
        raise ValueError("Embedding must be a finite two-dimensional array")
    if not 1 <= n_clusters <= len(embedding):
        raise ValueError("n_clusters must be between one and the number of rows")
    target = Path(save_path)
    if target.suffix != ".npy":
        raise ValueError("save_path must end in .npy")
    if target.exists():
        raise FileExistsError('Cluster output already exists; choose a new path')
    target.parent.mkdir(parents=True, exist_ok=True)
    model = KMeans(n_clusters=n_clusters, random_state=0, n_init=n_init).fit(embedding)
    np.save(target, model.labels_)
    np.save(target.with_suffix(".centroids.npy"),model.cluster_centers_)
    target.with_suffix(".json").write_text(json.dumps({
        "n_clusters": n_clusters, "n_init": n_init, "random_state": 0,
        "inertia": float(model.inertia_), "iterations": int(model.n_iter_),
        "labels": str(target), "sklearn":sklearn.__version__,
        "embedding_sha256":hashlib.sha256(Path(emb_path).read_bytes()).hexdigest(),
    }, indent=2) + "\n")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("emb_path", type=Path)
    parser.add_argument("n_clusters", type=int)
    parser.add_argument("save_path", type=Path)
    parser.add_argument("--n_init", type=int, default=1)
    args = parser.parse_args()
    clustering(args.emb_path, args.n_clusters, args.save_path, args.n_init)
