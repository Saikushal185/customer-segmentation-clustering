"""Customer segmentation with K-means.

Cluster the standardized RFM features with K-means and report internal metrics
that need no labels (silhouette, Davies-Bouldin).
"""
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "customers.csv"
FEATURES = ["recency_days", "frequency", "monetary"]


def main():
    df = pd.read_csv(DATA)
    X = df[FEATURES].to_numpy()
    Xs = StandardScaler().fit_transform(X)
    k = df["true_segment"].nunique()

    y_true = df["true_segment"].to_numpy()
    labels = KMeans(n_clusters=k, n_init=10, random_state=23).fit_predict(Xs)
    sil = silhouette_score(Xs, labels)
    dbi = davies_bouldin_score(Xs, labels)
    ari = adjusted_rand_score(y_true, labels)
    print(f"{len(df):,} customers, k={k}")
    print(f"kmeans  silhouette={sil:.3f}  DBI={dbi:.3f}  ARI={ari:.3f}")


if __name__ == "__main__":
    main()
