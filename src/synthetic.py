"""Clearly labeled synthetic data for offline software verification only."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.core import DATE, TARGET, dump, sha


def generate(path, days=3000):
    rng = np.random.default_rng(42)
    dates = pd.date_range('2018-01-01', periods=days)
    t = np.arange(days)
    counts = 130000 + 15*t + 18000*np.sin(2*np.pi*(dates.dayofweek-2)/7) + 9000*np.sin(2*np.pi*t/365.25) + rng.normal(0, 4500, days)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({DATE: dates, TARGET: np.maximum(0, counts).astype(int)}).to_csv(path, index=False)
    dump(path.with_suffix('.source.json'), {'kind': 'synthetic', 'sha256': sha(path), 'warning': 'NOT City of Toronto observations'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default='data/synthetic.csv')
    p.add_argument('--days', type=int, default=3000)
    a = p.parse_args()
    generate(a.out, a.days)
