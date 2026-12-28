"""Correction learned from real days, tested day by day.

Input: one .npz per real day, written by real_check.py --save-rows (forecast of the station mean for the next 3 min:
model, persistence, trend and the truth, all as readings of the real stations).

For every sample (a forecast time and a step) the change from now is
    y   = truth - now          what really happened
    x_m = model - now          what the model says
    x_t = trend - now          what the 3 min trend says
and a correction is a number a (or b) that scales the change:
    model, scaled     now + a*x_m
    trend, scaled     now + b*x_t
    model + trend     now + a*x_m + b*x_t
The numbers are fitted by least squares on all days except one and scored on the day that was left out
(leave-one-day-out). Every day is scored with numbers that never saw this day.
If "model + trend" is not better than "trend, scaled", the model adds nothing to the trend on these days.

Usage: python real_correct.py day1.npz day2.npz ...      (at least 2 days)
"""
import os
import sys

import numpy as np


def load(path):
    z = np.load(path)
    y = (z["tto"] - z["po"]).ravel()
    xm = (z["fo"] - z["po"]).ravel()
    xt = (z["tro"] - z["po"]).ravel()
    op = np.repeat(z["open"], z["tto"].shape[1])
    ok = ~(np.isnan(y) | np.isnan(xm) | np.isnan(xt))
    return y[ok], xm[ok], xt[ok], op[ok]


def fit(cols, y):
    """least squares without intercept; cols: list of x arrays"""
    X = np.stack(cols, 1)
    return np.linalg.lstsq(X, y, rcond=None)[0]


def main():
    files = sys.argv[1:]
    if len(files) < 2:
        print("give at least 2 day files (.npz)")
        return 1
    days = {f: load(f) for f in files}
    names = {"pers": "persistence (now)", "trend": "trend (now + slope of 3 min)", "model": "model, as it is",
             "a": "model, scaled", "b": "trend, scaled", "ab": "model + trend"}
    err = {k: [] for k in names}      # per held-out day: array of absolute errors
    errop = {k: [] for k in names}    # same, only samples with an open window
    print("day                     samples  open | persist  trend   model | model,sc trend,sc model+trend |  fitted on the other days: a (model)  b (trend)  a, b together")
    for f in files:
        y, xm, xt, op = days[f]
        tr = [days[g] for g in files if g != f]
        Y = np.concatenate([d[0] for d in tr])
        XM = np.concatenate([d[1] for d in tr])
        XT = np.concatenate([d[2] for d in tr])
        a = fit([XM], Y)[0]
        b = fit([XT], Y)[0]
        ab = fit([XM, XT], Y)
        e = {"pers": np.abs(y), "trend": np.abs(y - xt), "model": np.abs(y - xm), "a": np.abs(y - a * xm),
             "b": np.abs(y - b * xt), "ab": np.abs(y - ab[0] * xm - ab[1] * xt)}
        for k in names:
            err[k].append(e[k])
            errop[k].append(e[k][op])
        print(f"{os.path.basename(f)[:22]:22s} {len(y):8d} {int(op.sum()):5d} | {e['pers'].mean():7.1f} {e['trend'].mean():6.1f} "
              f"{e['model'].mean():7.1f} | {e['a'].mean():7.1f} {e['b'].mean():8.1f} {e['ab'].mean():11.1f} |"
              f"  a {a:5.2f}   b {b:5.2f}   a {ab[0]:5.2f}, b {ab[1]:5.2f}")
    print("\nall days together (error of the station mean over the next 3 min, ppm; every day scored with numbers fitted on the other days)")
    for title, store in (("all samples", err), ("samples with an open window", errop)):
        n = sum(len(x) for x in store["pers"])
        if n == 0:
            print(f"  {title}: none")
            continue
        print(f"  {title} ({n} samples):")
        for k, label in names.items():
            v = np.concatenate(store[k])
            print(f"    {label:30s} {v.mean():6.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
