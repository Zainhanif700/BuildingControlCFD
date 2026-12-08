"""
Gate test on REAL days: use the model only when it expects a real change, otherwise use a simple rule.
Reads the .npz files of real_check.py --save-rows (same files as real_correct.py / real_regimes.py). Nothing is run,
nothing is trained.

For every forecast time the gate looks only at what is known then:
  g = largest change the model forecasts within the 3 min, max |model - now|  [ppm]
and chooses
  g >= T    the model, scaled:  now + a * (model - now)
  g <  T    the simple rule:    the trend (or persistence = now, printed as a second column)
Second gate (open): the model only when a window is open (open flag of the file), otherwise the simple rule.

Everything is scored leave-one-day-out, like real_correct.py: for the day that is scored, a and T are fitted on the other
days only (T from a list, the one with the lowest error on the other days; T = 999 means "never the model").
The scale a is fitted by least squares on the samples of the other days that the gate lets through.

Usage: python real_gate.py day1.npz day2.npz ...      (at least 2 days)
"""
import os
import sys

import numpy as np

THRESH = (0.0, 3.0, 5.0, 8.0, 12.0, 20.0, 999.0)   # ppm; 0 = always the model, 999 = never


def load(path):
    z = np.load(path)
    fo, po, tro, tto = (np.asarray(z[k], dtype=float) for k in ("fo", "po", "tro", "tto"))
    op = np.asarray(z["open"]).astype(bool).reshape(-1)
    # same as real_correct.py: the change is taken from the persistence value of every step (po), not from the first step
    with np.errstate(all="ignore"):
        g = np.nanmax(np.abs(fo - po), axis=1)
    g = np.nan_to_num(g, nan=0.0)
    return {"dm": fo - po, "dt": tro - po, "y": tto - po, "g": g, "open": op}


def fit_a(day_list, sel):
    """least squares scale a for dm -> y over the rows chosen by sel(day) in the given days"""
    xs, ys = [], []
    for d in day_list:
        m = sel(d)
        ok = m[:, None] & ~(np.isnan(d["y"]) | np.isnan(d["dm"]))
        xs.append(d["dm"][ok])
        ys.append(d["y"][ok])
    x = np.concatenate(xs) if xs else np.zeros(0)
    y = np.concatenate(ys) if ys else np.zeros(0)
    return float((x * y).sum() / (x * x).sum()) if (x * x).sum() > 0 else 0.0


def errors(d, use_model, a, other):
    """abs error of every valid sample; other = 'trend' or 'pers' for the rows where the model is not used"""
    alt = d["dt"] if other == "trend" else np.zeros_like(d["y"])
    pred = np.where(use_model[:, None], a * d["dm"], alt)
    e = np.abs(d["y"] - pred)
    ok = ~(np.isnan(d["y"]) | np.isnan(d["dm"]) | np.isnan(d["dt"]))
    return e[ok]


def gate_g(T):
    return lambda d: d["g"] >= T


def gate_open(d):
    return d["open"]


def best_T(train, other):
    """T with the lowest pooled error on the training days (a fitted on the same days for this T)"""
    best = None
    for T in THRESH:
        sel = gate_g(T)
        a = fit_a(train, sel) if T < 999 else 0.0
        e = np.concatenate([errors(d, sel(d), a, other) for d in train])
        if best is None or e.mean() < best[0]:
            best = (e.mean(), T, a)
    return best[1], best[2]


def main():
    files = sys.argv[1:]
    if len(files) < 2:
        print("give at least 2 day files (.npz)")
        return 1
    days = {f: load(f) for f in files}
    cols = ["persistence", "trend", "model scaled", "gate g, else trend", "gate g, else persist", "open, else trend",
            "open, else persist"]
    err = {c: [] for c in cols}
    print("day                     samples | persist  trend  model,sc | gate g (else trend)  T   a | gate g (else persist)  T   a | "
          "open gate (else trend)")
    for f in files:
        d = days[f]
        train = [days[g] for g in files if g != f]
        y = d["y"]
        ok = ~(np.isnan(y) | np.isnan(d["dm"]) | np.isnan(d["dt"]))
        n = int(ok.sum())
        a_all = fit_a(train, lambda x: np.ones(len(x["g"]), bool))
        allrow = np.ones(len(d["g"]), bool)
        e = {"persistence": errors(d, np.zeros(len(d["g"]), bool), 0.0, "pers"),
             "trend": errors(d, np.zeros(len(d["g"]), bool), 0.0, "trend"),
             "model scaled": errors(d, allrow, a_all, "trend")}
        info = {}
        for other, name in (("trend", "gate g, else trend"), ("pers", "gate g, else persist")):
            T, a = best_T(train, other)
            e[name] = errors(d, gate_g(T)(d), a, other)
            info[other] = (T, a)
        a_open = fit_a(train, gate_open)
        e["open, else trend"] = errors(d, gate_open(d), a_open, "trend")
        e["open, else persist"] = errors(d, gate_open(d), a_open, "pers")
        for c in cols:
            err[c].append(e[c])
        print(f"{os.path.basename(f)[:22]:22s} {n:8d} | {e['persistence'].mean():7.1f} {e['trend'].mean():6.1f} "
              f"{e['model scaled'].mean():8.1f} | {e['gate g, else trend'].mean():16.1f} {info['trend'][0]:4.0f} {info['trend'][1]:5.2f} | "
              f"{e['gate g, else persist'].mean():18.1f} {info['pers'][0]:4.0f} {info['pers'][1]:5.2f} | {e['open, else trend'].mean():10.1f}")
    print("\nall days together (error of the station mean over the next 3 min, ppm; every day scored with T and a fitted on the other days)")
    n = sum(len(x) for x in err["persistence"])
    print(f"  all samples ({n} samples):")
    for c in cols:
        print(f"    {c:24s} {np.concatenate(err[c]).mean():6.2f}")
    print("\nFor information (all days together, a fitted on the same days, NOT leave-one-day-out): error for each fixed T")
    allr = list(days.values())
    for T in THRESH:
        sel = gate_g(T)
        a = fit_a(allr, sel) if T < 999 else 0.0
        et = np.concatenate([errors(d, sel(d), a, "trend") for d in allr])
        ep = np.concatenate([errors(d, sel(d), a, "pers") for d in allr])
        share = np.mean(np.concatenate([sel(d) for d in allr]))
        print(f"    T = {T:5.0f} ppm: model used at {100 * share:5.1f} % of the times, a = {a:5.2f}, else trend {et.mean():6.2f}, else persistence {ep.mean():6.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
