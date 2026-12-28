"""Keeps only the forecast times that two replays have in common, so that two models are counted on the same events.

Why: the stations that have enough past data at a forecast time depend on the history length of the model (15 minutes need more
data than 6 minutes). The mean CO2 of the stations (pm, tm) then comes from different stations, and the two replays do not count
the same events. This script keeps a forecast time only if both replays have it and both have the same measured values there
(pm and tm equal: the same stations were used). The forecasts and the trend values are not changed.

Usage: python real_same_rows.py <folder A> <folder B> <out folder>
  A, B     result folders of two replays (one <date>.npz per day, from real_check.py --save-rows)
  out      gets the subfolders A and B with the reduced day files; real_warn.py reads them like the originals
"""
import os
import sys
import glob

import numpy as np


def same(x, y):
    """equal values, NaN equal to NaN (per row)"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    eq = np.isclose(x, y, rtol=0.0, atol=1e-3) | (np.isnan(x) & np.isnan(y))
    return eq.reshape(len(x), -1).all(1)


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    da, db, out = sys.argv[1:4]
    os.makedirs(os.path.join(out, "A"), exist_ok=True)
    os.makedirs(os.path.join(out, "B"), exist_ok=True)
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(da, "20??-??-??.npz")))
    if not names:
        print(f"no day files in {da}")
        sys.exit(1)
    print(f"{'day':12s} {'rows A':>7s} {'rows B':>7s} {'same time':>10s} {'same stations':>14s}")
    tot = [0, 0, 0, 0]
    for n in names:
        pb = os.path.join(db, n)
        if not os.path.isfile(pb):
            print(f"{n[:-4]:12s} missing in {db}")
            continue
        a, b = np.load(os.path.join(da, n)), np.load(pb)
        ta, tb = np.round(a["t"], 3), np.round(b["t"], 3)
        common, ia, ib = np.intersect1d(ta, tb, return_indices=True)
        keep = same(a["pm"][ia], b["pm"][ib]) & same(a["tm"][ia], b["tm"][ib])
        ia, ib = ia[keep], ib[keep]
        for src, idx, sub in ((a, ia, "A"), (b, ib, "B")):
            np.savez(os.path.join(out, sub, n), **{k: src[k][idx] for k in src.files})
        print(f"{n[:-4]:12s} {len(ta):7d} {len(tb):7d} {len(common):10d} {len(ia):14d}")
        for i, v in enumerate((len(ta), len(tb), len(common), len(ia))):
            tot[i] += v
    print(f"{'all days':12s} {tot[0]:7d} {tot[1]:7d} {tot[2]:10d} {tot[3]:14d}")


if __name__ == "__main__":
    main()
