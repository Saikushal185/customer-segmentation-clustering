# 👥 Customer Segmentation — Clustering

Segment a customer base from **RFM-style behaviour** (recency, frequency,
monetary, tenure, basket size) using three classic algorithms — **K-means**,
**DBSCAN**, and **hierarchical** clustering — and judge them with both
label-free internal metrics and the Adjusted Rand Index against planted
ground-truth segments.

## What this project demonstrates
- **Three clustering paradigms** — centroid (K-means), density (DBSCAN), and
  linkage (agglomerative) — and where each one wins or breaks.
- **Honest evaluation without labels** — silhouette and Davies-Bouldin, plus
  ARI (only because the synthetic data has a known truth) to validate them.
- **Interpretation, not just labels** — a per-cluster profile table that turns
  clusters into actionable personas (Champions, Loyal, At-Risk, Bargain).
- **Why DBSCAN struggles here** — on Gaussian blobs of differing density it
  over-segments and dumps ~20% of customers into "noise".

## Demo

```text
$ python3 src/cluster.py
1,600 customers, 4 true segments

method         clusters  silhouette     DBI     ARI
kmeans                4       0.438   0.847   0.934
dbscan                7       0.379   0.817   0.716
agglomerative         4       0.431   0.859   0.957

Best match to true segments: agglomerative (ARI=0.9571)

Cluster profiles (agglomerative):
   recency_days  frequency  monetary  tenure_months  avg_basket
0          25.4       17.9    1308.1           30.0        72.7   <- Loyal
1         120.4        6.1     550.9           33.7        59.2   <- At-Risk
2          39.6       13.9     480.8           16.0        33.7   <- Bargain
3           8.7       31.8    2327.3           40.3        95.7   <- Champions
```

Hierarchical (Ward) clustering recovers the four segments almost perfectly
(ARI 0.96); the profile table reads straight off as marketing personas.
`reports/clusters.png` shows the PCA scatter and a dendrogram.

## Methods

| Method | Where | Idea |
|---|---|---|
| K-means | `src/cluster.py` | k spherical centroids; fast, needs k |
| DBSCAN | `src/cluster.py` | density-connected; finds k + noise, eps-sensitive |
| Agglomerative | `src/cluster.py` | Ward linkage; dendrogram + nested structure |

## Project structure
```
customer-segmentation-clustering/
├── data/customers.csv      # generated RFM features + hidden true_segment
├── src/
│   ├── generate_data.py    # four Gaussian customer segments
│   └── cluster.py          # K-means/DBSCAN/agglo, metrics, PCA + dendrogram
├── reports/                # metrics.json, clusters.png
├── requirements.txt
├── torun.txt
└── license.md
```

## Run it
```bash
./run.sh        # or see torun.txt
```

**Production swap**: scale to mini-batch K-means or HDBSCAN for large customer
bases, choose k via the elbow/silhouette sweep, and feed cluster IDs as
features into downstream churn/LTV models.
