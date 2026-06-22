"""Synthetic customer behaviour with planted segments.

Generates RFM-style features (recency, frequency, monetary) plus tenure and
average basket size for four latent customer types — Champions, Loyal,
At-Risk, and Bargain-Hunters — each a Gaussian blob in feature space with a
different size. The true segment label is written for scoring (ARI); the
clustering code never reads it.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "customers.csv"
SEED = 23
RNG = np.random.default_rng(SEED)

# segment: (count, recency_days, frequency, monetary, tenure_mo, basket)
SEGMENTS = {
    "Champions":       (350, (8, 4),  (32, 6), (2400, 400), (40, 8), (95, 18)),
    "Loyal":           (500, (25, 8), (18, 4), (1300, 250), (30, 9), (72, 15)),
    "At-Risk":         (300, (120, 30), (6, 2), (550, 150), (34, 10), (60, 14)),
    "Bargain-Hunters": (450, (40, 15), (14, 5), (480, 120), (16, 6), (34, 9)),
}


def main():
    rows = []
    for name, (n, rec, freq, mon, ten, bas) in SEGMENTS.items():
        recency = np.clip(RNG.normal(*rec, n), 1, None)
        frequency = np.clip(RNG.normal(*freq, n), 1, None)
        monetary = np.clip(RNG.normal(*mon, n), 10, None)
        tenure = np.clip(RNG.normal(*ten, n), 1, None)
        basket = np.clip(RNG.normal(*bas, n), 5, None)
        for r, f, m, t, b in zip(recency, frequency, monetary, tenure, basket):
            rows.append((round(r, 1), round(f, 1), round(m, 2),
                         round(t, 1), round(b, 2), name))
    df = pd.DataFrame(rows, columns=[
        "recency_days", "frequency", "monetary",
        "tenure_months", "avg_basket", "true_segment"])
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df):,} customers across {len(SEGMENTS)} true segments "
          f"to {OUT}")


if __name__ == "__main__":
    main()
