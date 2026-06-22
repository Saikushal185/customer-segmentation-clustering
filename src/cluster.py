"""Customer segmentation: K-means vs DBSCAN vs hierarchical.

Each algorithm clusters the standardized RFM features. We report internal
metrics that need no labels (silhouette, Davies-Bouldin) and the Adjusted Rand
Index against the planted segments to show which method recovers the truth.
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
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
    print(f"\nWrote {REPORTS/'metrics.json'}")


if __name__ == "__main__":
    main()
