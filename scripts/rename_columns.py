"""Robustness check helper: copy a CSV with every column renamed to col_00, col_01, ...

Usage: python scripts/rename_columns.py train.csv renamed_train.csv [--target contact --new-target outcome]
Reads and writes in chunks. Use the same call (without --target) for the matching test file.
"""
import argparse

import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("src")
p.add_argument("dst")
p.add_argument("--target")
p.add_argument("--new-target", default="outcome")
a = p.parse_args()
header = list(pd.read_csv(a.src, nrows=0, dtype=str).columns)
feats = [c for c in header if c != a.target]
names = {c: f"col_{i:02d}" for i, c in enumerate(feats)}
if a.target:
    names[a.target] = a.new_target
for i, chunk in enumerate(pd.read_csv(a.src, dtype=str, keep_default_na=False, na_filter=False, chunksize=200_000)):
    chunk.rename(columns=names).to_csv(a.dst, mode="a" if i else "w", header=i == 0, index=False)
print(f"wrote {a.dst}; target column is now {names.get(a.target, '(none)')}")
