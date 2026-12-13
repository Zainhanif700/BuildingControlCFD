"""
Warning rules tested offline on the saved forecasts of real days (no model is run, takes seconds).

Input: the .npz files of real_check.py --save-rows (run_real_correct.sh writes them, for example
~/real_layout/correct_auto_st_real6a_warn/*.npz). They hold, for every forecast time, the station mean over the next 3 min: model
forecast, persistence, trend and what really happened, in ppm as the stations read them.

The test is the one of real_check.py: only forecast times where the station mean is below the limit now. A forecast time is a real
case if the station mean reaches the limit within the next 3 min. A warning is given when the rule's forecast maximum reaches
limit - margin. Checks that follow each other (30 s apart) are counted as ONE event (real) or ONE false-alarm episode.

Rules (every rule gets its own margin, see below):
  persistence                    the mean stays as it is
  trend                          now + slope of the last 3 min
  model                          the model forecast
  average                        mean of the model forecast and the trend forecast
  both (min)                     warns only if the model AND the trend are near the limit (smaller of the two maxima)
  ... 2 in a row                 the rule has to fire at 2 checks in a row (the warning comes 30 s later)
  ... rising R                   the rule fires only if the trend says the mean rises by at least R ppm in the next 3 min
                                 (R = 10 or 30). A mean that stays flat near the limit gives no warning.
  ... hold 2 min                 once the rule has fired the warning stays on for 2 min after the last firing, so that a
                                 warning that switches on and off counts as one warning
Margin: for every rule and limit the margin (steps of 5 ppm, -50 ... 100) is chosen so that the share of real events that get a
warning is at least --min-found (default 100 %), and among those the fewest false-alarm episodes. One margin for all days together.
It is chosen on the same samples it is scored on, so the numbers are optimistic (fair between the rules, not as a forecast).
--fixed-margin M uses the same margin M for every rule instead.

Horizon: the number of forecast steps is read from the files (6 steps = 3 min; 12 = 6 min; 20 = 10 min). Everything below that says
"3 min" means this horizon.
Lead time: for a real event, the time from the first warning to the moment the mean reaches the limit. It is at most the horizon
(180 s for 3 min), because a real case is defined as "reaches the limit within the horizon".
--tolerance-min W (default: the horizon): a warning counts as false only if the limit is NOT reached within the next W minutes. With
W = 10 and a 3 min horizon a warning 5 min before a real rise is not false. The real events (and the lead time) are always the
cases within the horizon.

Usage: python real_warn.py day1.npz day2.npz ...    [--min-found 1.0] [--step 30] [--fixed-margin 25] [--tolerance-min 10]
"""
import argparse
import warnings

import numpy as np

import stations as st

OFF = st.CO2_OUTDOOR
LIMITS = (700.0, 800.0, 1000.0)
MARGINS = np.arange(-50.0, 100.1, 5.0)
FC_STEP = 30.0       # s between the 6 forecast steps of the 3 min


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
            d["tm"] = tm
            d["rise"] = trm[:, -1] - pm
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
            d["tm"] = tto + OFF
            d["rise"] = np.nan_to_num(tro[:, -1] - po[:, -1], nan=0.0)
            d["s_pers"] = d["now"]
            d["s_trend"] = np.nanmax(tro, 1) + OFF
            d["s_model"] = np.nanmax(fo, 1) + OFF
            d["s_avg"] = np.nanmax((fo + tro) / 2.0, 1) + OFF
            d["exact"] = False
        d["real_max"] = np.nanmax(d["tm"], 1)
    d["s_both"] = np.minimum(d["s_model"], d["s_trend"])
    d["hmin"] = d["tm"].shape[1] * FC_STEP / 60.0        # forecast horizon [min]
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


def hold(raw, t, checks, step):
    """the warning stays on for `checks` checks after the rule fired the last time"""
    if checks <= 0:
        return raw
    out = np.zeros(len(raw), bool)
    left = 0
    for i in range(len(raw)):
        if i > 0 and t[i] - t[i - 1] > 1.5 * step:
            left = 0
        if raw[i]:
            left = checks
            out[i] = True
        elif left > 0:
            out[i] = True
            left -= 1
    return out


def reach_within(d, limit, minutes):
    """True where the station mean is at or above the limit at some time in the next `minutes` (or within the 3 min cases)"""
    t, now = d["t"], d["now"]
    out = np.zeros(len(t), bool)
    for i in range(len(t)):
        hi = t[i] + minutes * 60.0
        j = i + 1
        while j < len(t) and t[j] <= hi:
            if now[j] >= limit:
                out[i] = True
                break
            j += 1
    return out | (d["valid"] & (d["real_max"] >= limit))


def count(d, spec, limit, margin, step, tolerance):
    """returns a dict: real events, real events with a warning, false-alarm episodes, longest false-alarm episode [min],
    false-alarm checks and the lead time [s] of every found event"""
    key, n_row, gate, hold_checks = spec
    t, valid, now = d["t"], d["valid"], d["now"]
    raw = valid & (d[key] >= limit - margin)
    if gate is not None:
        raw = raw & (d["rise"] >= gate)
    warn = hold(in_a_row(raw, t, n_row, step), t, hold_checks, step)
    is_real = valid & (d["real_max"] >= limit)
    reach = is_real if tolerance <= d["hmin"] + 1e-9 else reach_within(d, limit, tolerance)
    hit = d["tm"] >= limit
    first = np.where(hit.any(1), hit.argmax(1), 0)
    runs = {"real": [], "fa": []}
    cur, last_t = None, None
    fa_checks = 0
    for i in range(len(t)):
        if not valid[i] or now[i] >= limit:
            cur = None
            continue
        kind = "real" if is_real[i] else ("fa" if (warn[i] and not reach[i]) else None)
        fa_checks += bool(kind == "fa")
        joined = cur == kind and last_t is not None and t[i] - last_t <= 1.5 * step
        if kind and not joined:
            runs[kind].append([0, False, None])
        if kind:
            runs[kind][-1][0] += 1
            if kind == "real" and warn[i] and runs[kind][-1][2] is None:
                runs[kind][-1][1] = True
                runs[kind][-1][2] = FC_STEP * (first[i] + 1)
        cur, last_t = kind, t[i]
    longest = max([n for n, _, _ in runs["fa"]], default=0) * step / 60.0
    return {"ev": len(runs["real"]), "found": sum(1 for _, w, _ in runs["real"] if w), "fae": len(runs["fa"]),
            "longest": longest, "fchk": fa_checks, "leads": [x for _, _, x in runs["real"] if x is not None]}


def total(days, spec, limit, margin, step, tolerance):
    r = [count(d, spec, limit, margin, step, tolerance) for d in days]
    return {"ev": sum(x["ev"] for x in r), "found": sum(x["found"] for x in r), "fae": sum(x["fae"] for x in r),
            "longest": max(x["longest"] for x in r), "fchk": sum(x["fchk"] for x in r),
            "leads": [v for x in r for v in x["leads"]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--step", type=float, default=30.0, help="time between two forecast times [s]")
    ap.add_argument("--min-found", type=float, default=1.0, help="share of the real events that must get a warning (0-1)")
    ap.add_argument("--fixed-margin", type=float, default=None, help="use this margin [ppm] for every rule")
    ap.add_argument("--tolerance-min", type=float, default=None,
                    help="a warning is false only if the limit is not reached within this many minutes (default: the horizon)")
    ap.add_argument("--sweep", action="store_true",
                    help="instead of the best margin: for trend, model, average and both, every margin from -20 to 100 ppm (steps of 10) "
                         "with found events, false episodes and lead time (the trade-off)")
    ap.add_argument("--sweep-limits", type=float, nargs="+", default=[800.0])
    ap.add_argument("--limits", type=float, nargs="+", default=None,
                    help="check only these limits [ppm], for example --limits 700 800 (default: 700 800 1000)")
    a = ap.parse_args()
    limits = tuple(a.limits) if a.limits else LIMITS
    days = [load(f) for f in a.files]
    hs = {d["hmin"] for d in days}
    assert len(hs) == 1, f"the files have different forecast horizons (minutes): {sorted(hs)}"
    hmin = hs.pop()
    if a.tolerance_min is None:
        a.tolerance_min = hmin
    print(f"forecast horizon of the files: {hmin:g} min")
    h2 = int(round(120.0 / a.step))
    if a.sweep:
        print(f"{len(days)} days: " + ", ".join(d["name"].replace("\\", "/").split("/")[-1] for d in days))
        if not all(d["exact"] for d in days):
            print("WARNING: old .npz files, the numbers are approximate. Run run_real_correct.sh again.")
        print("every margin on the same samples (no choice): a larger margin warns earlier and more often.")
        print("false episodes = separate stretches of warnings where the limit is not reached within "
              f"{a.tolerance_min:g} min. lead = time from the first warning of a found event to the moment the limit is reached "
              f"(max {hmin * 60:g} s).")
        for limit in a.sweep_limits:
            print(f"\nlimit {limit:g} ppm")
            print(f"  {'rule':10s} {'margin':>7s} {'events':>7s} {'found':>6s} {'false episodes':>15s} {'longest [min]':>14s} "
                  f"{'false checks':>13s} {'mean lead [s]':>14s} {'lead >= 60 s':>13s} {'lead >= 120 s':>14s}")
            for name, spec in (("trend", ("s_trend", 1, None, 0)), ("model", ("s_model", 1, None, 0)),
                               ("average", ("s_avg", 1, None, 0)), ("both (min)", ("s_both", 1, None, 0))):
                for m in np.arange(-20.0, 100.1, 10.0):
                    r = total(days, spec, limit, float(m), a.step, a.tolerance_min)
                    ld = r["leads"]
                    print(f"  {name:10s} {m:7.0f} {r['ev']:7d} {r['found']:6d} {r['fae']:15d} {r['longest']:14.1f} {r['fchk']:13d} "
                          f"{np.mean(ld) if ld else float('nan'):14.0f} {sum(1 for x in ld if x >= 60.0):6d}/{len(ld):<6d} "
                          f"{sum(1 for x in ld if x >= 120.0):7d}/{len(ld):<6d}")
                print()
        return
    rules = [("persistence", ("s_pers", 1, None, 0)), ("trend", ("s_trend", 1, None, 0)), ("model", ("s_model", 1, None, 0)),
             ("average", ("s_avg", 1, None, 0)), ("both (min)", ("s_both", 1, None, 0)),
             ("average, 2 in a row", ("s_avg", 2, None, 0)), ("both (min), 2 in a row", ("s_both", 2, None, 0)),
             ("average, rising 10", ("s_avg", 1, 10.0, 0)), ("average, rising 30", ("s_avg", 1, 30.0, 0)),
             ("both (min), rising 10", ("s_both", 1, 10.0, 0)), ("both (min), rising 30", ("s_both", 1, 30.0, 0)),
             ("average, hold 2 min", ("s_avg", 1, None, h2)), ("both (min), hold 2 min", ("s_both", 1, None, h2))]
    print(f"{len(days)} days: " + ", ".join(d["name"].replace("\\", "/").split("/")[-1] for d in days))
    if not all(d["exact"] for d in days):
        print("WARNING: old .npz files (made before the values of the warning test were saved): the numbers are approximate and do "
              "not match real_check.py. Run run_real_correct.sh again.")
    print("events = separate real events (checks that follow each other are one event); false episodes = separate stretches of "
          f"warnings where the limit is not reached within {a.tolerance_min:g} min. A real case reaches the limit within {hmin:g} min.")
    print("margin chosen on the same samples (optimistic, fair between the rules)." if a.fixed_margin is None
          else f"fixed margin {a.fixed_margin:g} ppm for every rule.")
    print(f"lead time = time from the first warning of a found event to the moment the mean reaches the limit (at most {hmin * 60:g} s).")
    sums = {name: {"ev": 0, "found": 0, "fae": 0, "leads": []} for name, _ in rules}
    for limit in limits:
        print(f"\nlimit {limit:g} ppm")
        print(f"  {'rule':26s} {'margin':>7s} {'events':>7s} {'found':>6s} {'false episodes':>15s} {'longest [min]':>14s} "
              f"{'right share':>12s} {'false checks':>13s} {'mean lead [s]':>14s} {'lead >= 60 s':>13s}")
        for name, spec in rules:
            if a.fixed_margin is not None:
                best_m, best = a.fixed_margin, total(days, spec, limit, a.fixed_margin, a.step, a.tolerance_min)
            else:
                best_m, best, best_key = None, None, None
                for m in MARGINS:
                    r = total(days, spec, limit, float(m), a.step, a.tolerance_min)
                    if r["ev"] == 0:
                        continue
                    ok = r["found"] / r["ev"] >= a.min_found - 1e-9
                    k = (0, r["fae"], r["fchk"], abs(m)) if ok else (1, -r["found"], r["fae"], abs(m))
                    if best_key is None or k < best_key:
                        best_m, best, best_key = float(m), r, k
            if best is None or best["ev"] == 0:
                print(f"  {name:26s} no real events")
                continue
            share = best["found"] / (best["found"] + best["fae"]) if best["found"] + best["fae"] else float("nan")
            ld = best["leads"]
            print(f"  {name:26s} {best_m:7.0f} {best['ev']:7d} {best['found']:6d} {best['fae']:15d} {best['longest']:14.1f} "
                  f"{100 * share:11.0f}% {best['fchk']:13d} {np.mean(ld) if ld else float('nan'):14.0f} "
                  f"{sum(1 for x in ld if x >= 60.0):6d}/{len(ld):<6d}")
            s = sums[name]
            s["ev"] += best["ev"]
            s["found"] += best["found"]
            s["fae"] += best["fae"]
            s["leads"] += ld
    if limits == LIMITS:
        print("\nsum over the three limits (the same rise counts once per limit it reaches)")
    else:
        print(f"\nsum over the limits {', '.join(f'{x:g}' for x in limits)} ppm (the same rise counts once per limit it reaches)")
    print(f"  {'rule':26s} {'events':>7s} {'found':>6s} {'false episodes':>15s} {'mean lead [s]':>14s}")
    for name, _ in rules:
        s = sums[name]
        print(f"  {name:26s} {s['ev']:7d} {s['found']:6d} {s['fae']:15d} {np.mean(s['leads']) if s['leads'] else float('nan'):14.0f}")


if __name__ == "__main__":
    main()
