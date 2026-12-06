"""Robustness check helper: write a synthetic classification CSV in chunks (flat memory).

Usage: python scripts/make_synthetic_csv.py 50000000 big.csv
Columns: id, a (float), b (int), c (category), d (int noise), label (common / mid / rare).
"""
import sys

import numpy as np
import pandas as pd

n, path = int(sys.argv[1]), sys.argv[2]
rng = np.random.default_rng(0)
chunk = 1_000_000
for i in range(0, n, chunk):
    m = min(chunk, n - i)
    a = rng.normal(size=m)
    b = rng.integers(0, 50, m)
    c = rng.choice(["x", "y", "z", "w"], m)
    score = a + (b % 5) * 0.3 + (c == "x") * 1.0 + rng.normal(scale=0.5, size=m)
    label = np.where(score > 2.2, "rare", np.where(score > 0.8, "mid", "common"))
    pd.DataFrame({"id": np.arange(i, i + m), "a": a.round(4), "b": b, "c": c,
                  "d": rng.integers(0, 1000, m), "label": label}).to_csv(
        path, mode="a" if i else "w", header=i == 0, index=False)
print(f"wrote {n:,} rows to {path}")
