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

