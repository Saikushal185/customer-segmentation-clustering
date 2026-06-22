"""Customer segmentation: K-means vs DBSCAN vs hierarchical.

Each algorithm clusters the standardized RFM features. We report internal
metrics that need no labels (silhouette, Davies-Bouldin) and — because this is
synthetic — the Adjusted Rand Index against the planted segments to show which
method recovers the true structure. Outputs a PCA scatter and a dendrogram,
plus a per-cluster profile table for interpretation.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "customers.csv"
REPORTS = ROOT / "reports"
FEATURES = ["recency_days", "frequency", "monetary",
            "tenure_months", "avg_basket"]


def score(name, labels, Xs, y_true):
    mask = labels != -1  # ignore DBSCAN noise for internal metrics
    n_clusters = len(set(labels[mask]))
    out = {"n_clusters": int(n_clusters),
           "noise_frac": round(float((labels == -1).mean()), 4),
           "ari": round(float(adjusted_rand_score(y_true, labels)), 4)}
    if n_clusters > 1:
        out["silhouette"] = round(float(silhouette_score(Xs[mask], labels[mask])), 4)
        out["davies_bouldin"] = round(float(davies_bouldin_score(Xs[mask], labels[mask])), 4)
    return out


def main():
    df = pd.read_csv(DATA)
    y_true = df["true_segment"].to_numpy()
    X = df[FEATURES].to_numpy()
    Xs = StandardScaler().fit_transform(X)
    k = df["true_segment"].nunique()

    models = {
        "kmeans": KMeans(n_clusters=k, n_init=10, random_state=23).fit_predict(Xs),
        "dbscan": DBSCAN(eps=0.5, min_samples=5).fit_predict(Xs),
        "agglomerative": AgglomerativeClustering(n_clusters=k).fit_predict(Xs),
    }

    results = {name: score(name, labels, Xs, y_true)
               for name, labels in models.items()}

    print(f"{len(df):,} customers, {k} true segments\n")
    print(f"{'method':<14} {'clusters':>8} {'silhouette':>11} "
          f"{'DBI':>7} {'ARI':>7}")
    for name, m in results.items():
        print(f"{name:<14} {m['n_clusters']:>8} "
              f"{m.get('silhouette', float('nan')):>11.3f} "
              f"{m.get('davies_bouldin', float('nan')):>7.3f} "
              f"{m['ari']:>7.3f}")
    best = max(results, key=lambda n: results[n]["ari"])
    print(f"\nBest match to true segments: {best} (ARI={results[best]['ari']})")

    # Cluster profiles for the best method (means per feature)
    df["cluster"] = models[best]
    profile = df.groupby("cluster")[FEATURES].mean().round(1)
    print("\nCluster profiles (" + best + "):")
    print(profile.to_string())

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(
        {"true_k": int(k), "methods": results, "best": best,
         "profiles": profile.reset_index().to_dict(orient="records")},
        indent=2))

    # PCA scatter coloured by best clustering
    pcs = PCA(n_components=2, random_state=23).fit_transform(Xs)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    sc = ax[0].scatter(pcs[:, 0], pcs[:, 1], c=models[best], cmap="tab10",
                       s=8, alpha=0.7)
    ax[0].set_title(f"{best} clusters (PCA projection)")
    ax[0].set_xlabel("PC1"); ax[0].set_ylabel("PC2")

    Z = linkage(Xs[np.random.default_rng(23).choice(len(Xs), 200, replace=False)],
                method="ward")
    dendrogram(Z, ax=ax[1], no_labels=True, color_threshold=0)
    ax[1].set_title("Hierarchical dendrogram (200-customer sample)")
    fig.tight_layout()
    fig.savefig(REPORTS / "clusters.png", dpi=110)
    print(f"\nWrote {REPORTS/'metrics.json'} and {REPORTS/'clusters.png'}")


if __name__ == "__main__":
    main()
