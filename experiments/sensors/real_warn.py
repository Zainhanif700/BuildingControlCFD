"""
Warning rules tested offline on the saved forecasts of real days (no model is run, takes seconds).

Input: the .npz files of real_check.py --save-rows (run_real_correct.sh writes them, for example ~/real_layout/correct_auto_st_real6a_base_back/*.npz).
For every forecast time they hold the station mean over the next 3 min: model forecast (fo), persistence (po), trend (tro) and
what really happened (tto), as ppm above outdoor air.

The test is the one of real_check.py: only forecast times where the station mean is below the limit now. A forecast time is a real
case if the station mean reaches the limit within the next 3 min. A warning is given when the rule's forecast maximum reaches
limit - margin. Checks that follow each other (30 s apart) are counted as ONE event (real) or ONE false-alarm episode.

Rules (every rule gets its own margin, see below):
  persistence                    the mean stays as it is
  trend                          now + slope of the last 3 min
  model                          the model forecast
  average                        mean of the model forecast and the trend forecast
  both (min)                     warns only if the model AND the trend are near the limit (smaller of the two maxima)
  ... N in a row                 the rule has to fire at N checks in a row (N = 2 or 3). The warning comes (N-1) x 30 s later.
Margin: for every rule and limit the margin (steps of 5 ppm, -50 ... 100) is chosen so that the share of real events that get a
warning is at least --min-found (default 100 %), and among those the fewest false-alarm episodes. One margin for all days together.
It is chosen on the same samples as it is scored on, so the numbers are optimistic (fair between the rules, not as a forecast).
--fixed-margin M uses the same margin M for every rule instead (compare with the columns "now below" of real_check.py).

Usage: python real_warn.py day1.npz day2.npz ...    [--min-found 1.0] [--step 30] [--fixed-margin 25]
"""
import argparse
import warnings

import numpy as np

import stations as st

OFF = st.CO2_OUTDOOR
LIMITS = (700.0, 800.0, 1000.0)
MARGINS = np.arange(-50.0, 100.1, 5.0)


def load(path):
    z = np.load(path)
    order = np.argsort(z["t"])
    d = {"t": z["t"][order]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if "tm" in z.files:
            # exact values of the warning test of real_check.py (ppm, as the stations read them)
            pm, tm, fm, trm = (z[k][order] for k in ("pm", "tm", "fm", "trm"))
            d["valid"] = ~np.isnan(tm).all(1)
            d["now"] = pm
            d["real_max"] = np.nanmax(tm, 1)
            d["s_pers"] = pm
            d["s_trend"] = np.nanmax(trm, 1)
            d["s_model"] = np.nanmax(fm, 1)
            d["s_avg"] = np.nanmax((fm + trm) / 2.0, 1)
            d["exact"] = True
        else:
            # old files: rebuilt from the per-step means over the stations that had a reading (a few checks can differ)
            fo, po, tro, tto = (z[k][order] for k in ("fo", "po", "tro", "tto"))
            d["valid"] = ~np.isnan(tto).all(1)
            d["now"] = np.nanmean(po, 1) + OFF
            d["real_max"] = np.nanmax(tto, 1) + OFF
            d["s_pers"] = d["now"]
            d["s_trend"] = np.nanmax(tro, 1) + OFF
            d["s_model"] = np.nanmax(fo, 1) + OFF
            d["s_avg"] = np.nanmax((fo + tro) / 2.0, 1) + OFF
            d["exact"] = False
    d["s_both"] = np.minimum(d["s_model"], d["s_trend"])
    d["name"] = path
    return d


def in_a_row(raw, t, n, step):
    """warn only if the rule fired at this and the n-1 checks before (each 30 s apart)"""
    if n <= 1:
        return raw
    out = raw.copy()
    for i in range(len(raw)):
        ok = raw[i]
        for j in range(1, n):
            if i - j < 0 or not raw[i - j] or t[i - j + 1] - t[i - j] > 1.5 * step:
                ok = False
                break
        out[i] = ok
    return out


def count(d, score, n_row, limit, margin, step):
    """returns (real events, real events with a warning, false-alarm episodes, longest false-alarm episode [min],
    real checks, found checks, false-alarm checks)"""
    t, valid, now = d["t"], d["valid"], d["now"]
    raw = np.where(valid, score >= limit - margin, False)
    warn = in_a_row(raw, t, n_row, step)
    is_real = np.where(valid, d["real_max"] >= limit, False)
    runs = {"real": [], "fa": []}
    cur, last_t = None, None
    rc = fc = fa_checks = 0
    for i in range(len(t)):
        if not valid[i] or now[i] >= limit:
            cur = None
            continue
        kind = "real" if is_real[i] else ("fa" if warn[i] else None)
        rc += bool(is_real[i])
        fc += bool(is_real[i] and warn[i])
        fa_checks += bool((not is_real[i]) and warn[i])
        joined = cur == kind and last_t is not None and t[i] - last_t <= 1.5 * step
        if kind and not joined:
            runs[kind].append([0, False])
        if kind:
            runs[kind][-1][0] += 1
            runs[kind][-1][1] = runs[kind][-1][1] or bool(warn[i])
        cur, last_t = kind, t[i]
    longest = max([n for n, _ in runs["fa"]], default=0) * step / 60.0
    return (len(runs["real"]), sum(1 for _, w in runs["real"] if w), len(runs["fa"]), longest, rc, fc, fa_checks)


def total(days, key, n_row, limit, margin, step):
    r = np.array([count(d, d[key], n_row, limit, margin, step) for d in days], float)
    return (int(r[:, 0].sum()), int(r[:, 1].sum()), int(r[:, 2].sum()), float(r[:, 3].max()),
            int(r[:, 4].sum()), int(r[:, 5].sum()), int(r[:, 6].sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--step", type=float, default=30.0, help="time between two forecast times [s]")
    ap.add_argument("--min-found", type=float, default=1.0, help="share of the real events that must get a warning (0-1)")
    ap.add_argument("--fixed-margin", type=float, default=None, help="use this margin [ppm] for every rule")
    a = ap.parse_args()
    days = [load(f) for f in a.files]
    rules = [("persistence", "s_pers", 1), ("trend", "s_trend", 1), ("trend, 2 in a row", "s_trend", 2), ("trend, 3 in a row", "s_trend", 3),
             ("model", "s_model", 1), ("model, 2 in a row", "s_model", 2), ("model, 3 in a row", "s_model", 3),
             ("average", "s_avg", 1), ("average, 2 in a row", "s_avg", 2), ("average, 3 in a row", "s_avg", 3),
             ("both (min)", "s_both", 1), ("both (min), 2 in a row", "s_both", 2), ("both (min), 3 in a row", "s_both", 3)]
    print(f"{len(days)} days: " + ", ".join(d["name"].replace("\\", "/").split("/")[-1] for d in days))
    if not all(d["exact"] for d in days):
        print("WARNING: old .npz files (made before the values of the warning test were saved): the numbers are approximate and do "
              "not match real_check.py. Run run_real_correct.sh again.")
    print("events = separate real events (checks that follow each other are one event); false episodes = separate stretches of "
          "warnings without a real case.")
    print("margin chosen on the same samples (optimistic, fair between the rules)." if a.fixed_margin is None
          else f"fixed margin {a.fixed_margin:g} ppm for every rule.")
    sums = {name: [0, 0, 0] for name, _, _ in rules}
    for limit in LIMITS:
        print(f"\nlimit {limit:g} ppm")
        print(f"  {'rule':26s} {'margin':>7s} {'events':>7s} {'found':>6s} {'false episodes':>15s} {'longest [min]':>14s} "
              f"{'right share':>12s} {'real checks':>12s} {'found checks':>13s} {'false checks':>13s}")
        for name, key, n_row in rules:
            if a.fixed_margin is not None:
                best_m, best = a.fixed_margin, total(days, key, n_row, limit, a.fixed_margin, a.step)
            else:
                best_m, best, best_key = None, None, None
                for m in MARGINS:
                    r = total(days, key, n_row, limit, float(m), a.step)
                    if r[0] == 0:
                        continue
                    ok = r[1] / r[0] >= a.min_found - 1e-9
                    k = (0, r[2], r[6], abs(m)) if ok else (1, -r[1], r[2], abs(m))
                    if best_key is None or k < best_key:
                        best_m, best, best_key = float(m), r, k
            if best is None or best[0] == 0:
                print(f"  {name:26s} no real events")
                continue
            ev, found, fae, longest, rc, fc, fchk = best
            share = found / (found + fae) if found + fae else float("nan")
            print(f"  {name:26s} {best_m:7.0f} {ev:7d} {found:6d} {fae:15d} {longest:14.1f} {100 * share:11.0f}% {rc:12d} {fc:13d} {fchk:13d}")
            s = sums[name]
            s[0] += ev
            s[1] += found
            s[2] += fae
    print("\nsum over the three limits (the same rise counts once per limit it reaches)")
    print(f"  {'rule':26s} {'events':>7s} {'found':>6s} {'false episodes':>15s}")
    for name, _, _ in rules:
        s = sums[name]
        print(f"  {name:26s} {s[0]:7d} {s[1]:6d} {s[2]:15d}")


if __name__ == "__main__":
    main()
