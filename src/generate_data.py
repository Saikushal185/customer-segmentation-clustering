"""Synthetic customer behaviour with planted segments.

Generates RFM-style features (recency, frequency, monetary) for four latent
customer types, each a Gaussian blob in feature space. The true segment label
is written for scoring; the clustering code never reads it.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "customers.csv"
SEED = 23
RNG = np.random.default_rng(SEED)

# segment: (count, recency_days, frequency, monetary)
SEGMENTS = {
    "Champions":       (350, (8, 4),  (32, 6), (2400, 400)),
    "Loyal":           (500, (25, 8), (18, 4), (1300, 250)),
    "At-Risk":         (300, (120, 30), (6, 2), (550, 150)),
    "Bargain-Hunters": (450, (40, 15), (14, 5), (480, 120)),
}


def main():
    rows = []
    for name, (n, rec, freq, mon) in SEGMENTS.items():
        recency = np.clip(RNG.normal(*rec, n), 1, None)
        frequency = np.clip(RNG.normal(*freq, n), 1, None)
        monetary = np.clip(RNG.normal(*mon, n), 10, None)
        for r, f, m in zip(recency, frequency, monetary):
            rows.append((round(r, 1), round(f, 1), round(m, 2), name))
    df = pd.DataFrame(rows, columns=[
        "recency_days", "frequency", "monetary", "true_segment"])
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df):,} customers across {len(SEGMENTS)} true segments "
          f"to {OUT}")


if __name__ == "__main__":
    main()
