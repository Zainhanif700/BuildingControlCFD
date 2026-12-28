"""
The model at the position of Station-C1 on REAL data: a "hidden point" test with a real sensor.
The model gets the six wall stations only (the same input as real_check.py). It forecasts the CO2 at the position of C1
(x 4.7935, y 4.5711, the model plane) for the next 3 min. C1 is not given to the model; its readings are the truth.

The CO2 above the outdoor level (400 ppm) is used everywhere. For every forecast time (every 30 s) and every number of people
(--people) the mean absolute error at C1 over the next 3 min is given for
  model                      the forecast of the model at the C1 position
  wall mean stays            the mean of the wall stations now, unchanged
  wall mean + trend          the same with the slope of the last 3 min
  wall mean stays x r        the wall mean times a constant r (r = best on these same data, so too optimistic, only to show
                             what a constant factor between C1 and the wall mean already gives)
  C1 stays (reference)       the last C1 reading, unchanged. Not possible without C1, only to see how much the CO2 at C1 moves.
The error of the model is also given after removing its mean bias on these data (too optimistic, shows the size of the shift).
Then the OFFSET: real offset = C1 minus the mean of the wall stations at the same time; model offset = forecast at C1 minus
forecast of the wall mean. Mean of both and the correlation (does the model get the sign and the size of the difference?),
for all times and split by the trend of the wall mean (rising, flat, falling, limit 0.8 ppm per minute).

  SENSOR_NO_DOORS=1 python real_c1_forecast.py --csv <export.csv> --tag st_real6g --t-from "2026-12-09 06:00" --t-to "2026-12-09 17:00"
(times are UTC; the export must contain station 9 = C1; the 6-station model; --calibrate-from/--calibrate-to shifts the wall
stations to each other like in real_check.py, C1 is never calibrated)
"""
import argparse
import bisect
from datetime import datetime, timezone

import numpy as np
import torch

import stations as st
import readers
import mapper
from diagnose_sensor import load_members
from demo_chain import forecast, T_OUT
from sensor_model import ROOM_VOLUME, CO2_PER_PERSON

OFF = st.CO2_OUTDOOR
GROUPS = (("all times", None), ("wall mean rising (> +0.8 ppm/min)", 1), ("wall mean flat (+-0.8 ppm/min)", 0),
          ("wall mean falling (< -0.8 ppm/min)", -1))


def utc(text):
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


def interp(times, values, t, max_gap=180.0):
    j = int(np.searchsorted(times, t))
    if j == 0 or j >= len(times) or times[j] - times[j - 1] > max_gap:
        return np.nan
    w = (t - times[j - 1]) / (times[j] - times[j - 1])
    return (1 - w) * values[j - 1] + w * values[j]


def trend_group(slope_ppm_min):
    return 1 if slope_ppm_min > 0.8 else (-1 if slope_ppm_min < -0.8 else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--t-from", required=True)
    ap.add_argument("--t-to", required=True)
    ap.add_argument("--people", type=float, nargs="+", default=[0.0, 20.0, 45.0])
    ap.add_argument("--auto", action="store_true",
                    help="also run a setting where the number of people is chosen from the past at every forecast time")
    ap.add_argument("--auto-people", type=float, nargs="+", default=[0.0, 10.0, 20.0, 35.0, 50.0, 70.0])
    ap.add_argument("--auto-back", type=float, nargs="+", default=[180.0, 360.0],
                    help="how far back [s] the past forecasts are that are compared with the measurements")
    ap.add_argument("--estimate", action="store_true",
                    help="also run a setting where the number of people is estimated from the CO2 rise of the wall mean (past only)")
    ap.add_argument("--est-window", type=float, default=600.0, help="seconds of the past used for the CO2 rise")
    ap.add_argument("--leak-per-hour", type=float, default=0.06,
                    help="air changes per hour of the closed room (from the night decay of 8-9 Dec 2026: about 0.06)")
    ap.add_argument("--est-max", type=float, default=80.0, help="largest number of people the estimate can give")
    ap.add_argument("--open-below", type=float, default=400.0)
    ap.add_argument("--open-speed", type=float, default=0.0)
    ap.add_argument("--calibrate-from", default=None)
    ap.add_argument("--calibrate-to", default=None)
    ap.add_argument("--step", type=float, default=30.0)
    ap.add_argument("--room", type=int, default=1)
    ap.add_argument("--c1-id", type=int, default=9)
    ap.add_argument("--c1-xy", type=float, nargs=2, default=[4.7935, 4.5711])
    ap.add_argument("--min-stations", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    dev = torch.device(a.device)
    models, ck = load_members(a.tag, dev)
    assert ck["stations"] == [s.name for s in st.STATIONS], \
        f"the model has the stations {ck['stations']}, this run has {[s.name for s in st.STATIONS]} (set SENSOR_NO_DOORS=1?)"
    hist_len = ck.get("hist", 12)
    recs = readers.read_export_csv(a.csv, room_id=a.room)
    wall_ids = {s.id for s in st.STATIONS}
    if a.calibrate_from and a.calibrate_to:
        c0, c1_ = utc(a.calibrate_from), utc(a.calibrate_to)
        med = {s.id: np.median([r["co2"] for r in recs if r["station"] == s.id and c0 <= r["time"] <= c1_] or [np.nan])
               for s in st.STATIONS}
        ref = np.nanmedian(list(med.values()))
        shift = {sid: (m - ref) if not np.isnan(m) else 0.0 for sid, m in med.items()}
        print("calibration window", a.calibrate_from, "-", a.calibrate_to, "UTC; shift of each wall station [ppm]:",
              {sid: round(float(v), 1) for sid, v in shift.items()})
        for r in recs:
            r["co2"] -= shift.get(r["station"], 0.0)
    by = {}
    for s in st.STATIONS:
        rr = sorted((r for r in recs if r["station"] == s.id), key=lambda r: r["time"])
        by[s.id] = {"recs": rr, "t": np.array([r["time"] for r in rr]), "c": np.array([r["co2"] for r in rr])}
    rc = sorted((r for r in recs if r["station"] == a.c1_id), key=lambda r: r["time"])
    if not rc:
        print(f"no readings of station {a.c1_id} (C1) in the export")
        return 1
    c1t, c1c = np.array([r["time"] for r in rc]), np.array([r["co2"] for r in rc])

    def window(sid, t, back=1500.0):
        b = by[sid]
        lo, hi = bisect.bisect_left(b["t"], t - back), bisect.bisect_right(b["t"], t + 1e-6)
        return b["recs"][lo:hi]

    def map_inputs(t, stations_used):
        flat = [r for s in stations_used for r in window(s.id, t)]
        return mapper.model_inputs(flat, t, 1.0, max_gap=180.0, open_below=a.open_below, interp_gap=900.0, stations=stations_used)

    t0, t1 = utc(a.t_from), utc(a.t_to)
    rows, skipped = [], 0
    steps_k = np.arange(1, T_OUT + 1)
    for t in np.arange(t0, t1 + 1e-6, a.step):
        avail = []
        for s in st.STATIONS:
            try:
                map_inputs(t, [s])
                avail.append(s)
            except ValueError:
                pass
        truth_c1 = np.array([interp(c1t, c1c, t + 30.0 * k) for k in steps_k]) - OFF
        if len(avail) < a.min_stations or np.isnan(truth_c1).all():
            skipped += 1
            continue
        base = map_inputs(t, avail)
        truth_w = np.array([[interp(by[s.id]["t"], by[s.id]["c"], t + 30.0 * k) for k in steps_k] for s in avail]) - OFF
        with np.errstate(all="ignore"):
            truth_wm = np.nanmean(truth_w, axis=0)
        c1_now = interp(c1t, c1c, t) - OFF
        now = base["hist"][:, -1]
        slope = (base["hist"][:, -1] - base["hist"][:, -7]) / 6.0                 # ppm per 30 s
        rows.append({"t": t, "avail": avail, "base": base, "truth_c1": truth_c1, "truth_wm": truth_wm, "c1_now": c1_now,
                     "wm_now": float(now.mean()), "slope": float(slope.mean()), "group": trend_group(float(slope.mean()) * 2.0),
                     "open_any": bool(base["open"].any())})
    if not rows:
        print("no forecast time with enough data in this time window")
        return 1

    est_n, est_info = [], []
    if a.estimate:
        # People from the CO2 rise of the wall mean (well-mixed room, mass balance), from the PAST only:
        #   people = room volume / CO2 per person * (slope [ppm/s] + leak * mean CO2 above outdoor [ppm])
        # slope = straight line through the wall mean of the last --est-window seconds, leak = air change rate of the closed room
        # [1/s] (--leak-per-hour). If a window counted as open within this time the fresh air is not known: the last estimate is kept.
        k_p = ROOM_VOLUME / CO2_PER_PERSON
        lam = a.leak_per_hour / 3600.0
        last = 20.0
        for i, row in enumerate(rows):
            t = row["t"]
            tt = np.arange(t - a.est_window, t + 1e-6, 30.0)
            with np.errstate(all="ignore"):
                vals = np.array([np.nanmean([interp(by[s.id]["t"], by[s.id]["c"], x) for s in row["avail"]]) for x in tt]) - OFF
            fin = ~np.isnan(vals)
            recent_open = any(r["open_any"] for r in rows[max(0, i - int(a.est_window / a.step) - 1):i + 1]
                              if t - r["t"] <= a.est_window)
            if recent_open or fin.sum() < 8:
                n_now, mode, sl = last, ("open" if recent_open else "gap"), np.nan
            else:
                sl = float(np.polyfit(tt[fin] - t, vals[fin], 1)[0])
                n_now = float(np.clip(k_p * (sl + lam * vals[fin].mean()), 0.0, a.est_max))
                mode = "est"
            last = n_now
            est_n.append(n_now)
            est_info.append((mode, sl))

    cand = sorted(set(a.people) | (set(a.auto_people) if a.auto else set()))
    res = {p: [] for p in cand}
    if a.estimate:
        res["est"] = []
    for i, row in enumerate(rows):
        base = row["base"]
        n = len(row["avail"])
        xyz_a = torch.tensor(base["xyz"])
        zc = float(xyz_a[:, 2].mean())
        q = torch.cat([xyz_a, torch.tensor([[a.c1_xy[0], a.c1_xy[1], zc]], dtype=xyz_a.dtype)], 0)
        V8 = np.where(base["open"] > 0, np.maximum(base["V"], a.open_speed), 0.0) if a.open_speed > 0 else base["V"]
        V = np.concatenate([V8, np.zeros(2, np.float32)])
        hh = torch.tensor(base["hist"])
        for p in cand:
            fc = forecast(models, q, xyz_a.unsqueeze(0), hh.unsqueeze(0), V, p, hist_len).numpy()      # (n + 1, T_OUT)
            fw, fcc = fc[:n].mean(0), fc[n]
            res[p].append({"fc_c1": fcc, "fc_wm": fw})
        if a.estimate:
            fc = forecast(models, q, xyz_a.unsqueeze(0), hh.unsqueeze(0), V, est_n[i], hist_len).numpy()
            res["est"].append({"fc_c1": fc[n], "fc_wm": fc[:n].mean(0)})

    shown = list(a.people)
    if a.estimate:
        shown.append("est")
        modes = [m for m, _ in est_info]
        print(f"estimate of the people from the CO2 rise: {100 * np.mean([m == 'est' for m in modes]):.0f} % of the times estimated, "
              f"{100 * np.mean([m == 'open' for m in modes]):.0f} % kept because a window counted as open, "
              f"{100 * np.mean([m == 'gap' for m in modes]):.0f} % kept because of a gap")
        print("   hour UTC   wall mean   slope [ppm/min]   estimated people (mean, lowest, highest)   times")
        hrs = np.array([datetime.fromtimestamp(r["t"], timezone.utc).hour for r in rows])
        for h in sorted(set(hrs)):
            m = hrs == h
            sl = np.array([est_info[i][1] for i in np.where(m)[0]])
            nn = np.array(est_n)[m]
            wmh = np.mean([rows[i]["wm_now"] for i in np.where(m)[0]]) + OFF
            print(f"   {h:02d}:00      {wmh:8.0f}   {np.nanmean(sl) * 60 if np.isfinite(sl).any() else float('nan'):15.1f}"
                  f"   {nn.mean():10.0f} {nn.min():8.0f} {nn.max():8.0f}   {int(m.sum()):12d}")
        print()
    if a.auto:
        # The people number is not measured. At every forecast time it is chosen from the PAST only, like in real_check.py --auto:
        # the forecasts made 3 and 6 min ago with every candidate number are compared with what the WALL stations then measured
        # (the wall mean; C1 is not used), and the candidate with the smallest error is used now. Only the steps that are already
        # in the past count. Without a past forecast the last choice (first: 20 people) is kept.
        by_t = {round(float(r["t"]), 3): i for i, r in enumerate(rows)}
        last, chosen = (20.0 if 20.0 in cand else cand[0]), []
        for i, row in enumerate(rows):
            score, used = {p: 0.0 for p in a.auto_people}, 0
            for back in a.auto_back:
                j = by_t.get(round(float(row["t"]) - back, 3))
                if j is None:
                    continue
                kmax = min(T_OUT, int(round(back / 30.0)))
                for p in a.auto_people:
                    d = np.abs(res[p][j]["fc_wm"][:kmax] - rows[j]["truth_wm"][:kmax])
                    d = d[~np.isnan(d)]
                    score[p] += float(d.mean()) if len(d) else 0.0
                used += 1
            best = min(a.auto_people, key=lambda p: score[p]) if used else last
            last = best
            chosen.append(best)
        res["auto"] = [res[chosen[i]][i] for i in range(len(rows))]
        shown.append("auto")
        print("auto: chosen people (share of the forecast times): " +
              ", ".join(f"{p:g} {100 * np.mean([c == p for c in chosen]):.0f} %" for p in a.auto_people))

    def label(p):
        if p == "auto":
            return "automatic choice of the"
        return "estimated (from the CO2 rise)" if p == "est" else f"{p:g}"

    ok_rows = [i for i, r in enumerate(rows)]
    print(f"{len(rows)} forecast times between {a.t_from} and {a.t_to} UTC ({skipped} without enough data), {len(models)} members, "
          f"{a.tag}; C1 = station {a.c1_id} at ({a.c1_xy[0]:g}, {a.c1_xy[1]:g}); all values are CO2 above 400 ppm in ppm\n")

    truth = np.array([r["truth_c1"] for r in rows])                              # (times, steps)
    wm_now = np.array([r["wm_now"] for r in rows])
    slope = np.array([r["slope"] for r in rows])
    c1_now = np.array([r["c1_now"] for r in rows])
    truth_wm = np.array([r["truth_wm"] for r in rows])
    grp = np.array([r["group"] for r in rows])
    valid = ~np.isnan(truth)
    stays = np.repeat(wm_now[:, None], T_OUT, 1)
    trend = wm_now[:, None] + slope[:, None] * steps_k[None, :]
    num = np.nansum(np.where(valid, stays * truth, 0.0))
    den = np.nansum(np.where(valid, stays * stays, 0.0))
    rfac = float(num / den) if den > 0 else np.nan
    own = np.repeat(c1_now[:, None], T_OUT, 1)

    def mae(pred, mask):
        m = valid & mask[:, None] & ~np.isnan(pred)
        return float(np.abs(pred - truth)[m].mean()) if m.any() else np.nan

    def bias(pred, mask):
        m = valid & mask[:, None] & ~np.isnan(pred)
        return float((pred - truth)[m].mean()) if m.any() else np.nan

    print("Mean absolute error at C1 over the next 3 min [ppm] (lower is better); mean bias = forecast minus C1 reading")
    for p in shown:
        fcc = np.array([r["fc_c1"] for r in res[p]])
        b_all = bias(fcc, np.ones(len(rows), bool))
        print(f"\nmodel with {label(p)} people")
        print(f"   {'group':38s} {'times':>6s} {'model':>7s} {'model-bias':>11s} {'wall stays':>11s} {'wall trend':>11s} "
              f"{'stays x r':>10s} {'C1 stays':>9s} {'model bias':>11s} {'wall-stays bias':>16s}")
        for name, g in GROUPS:
            mask = np.ones(len(rows), bool) if g is None else (grp == g)
            if mask.sum() == 0:
                continue
            print(f"   {name:38s} {int(mask.sum()):6d} {mae(fcc, mask):7.1f} {mae(fcc - b_all, mask):11.1f} {mae(stays, mask):11.1f} "
                  f"{mae(trend, mask):11.1f} {mae(rfac * stays, mask):10.1f} {mae(own, mask):9.1f} {bias(fcc, mask):+11.1f} "
                  f"{bias(stays, mask):+16.1f}")
    print(f"\n   (r = {rfac:.2f}, fitted on these data; 'model-bias' removes the mean bias of the model over all times)")

    print("\nOffset between C1 and the wall mean, per step of the forecast: real = C1 minus wall mean at the same time,"
          " model = forecast at C1 minus forecast of the wall mean")
    ok = valid & ~np.isnan(truth_wm)
    real_off = truth - truth_wm
    for p in shown:
        mo = np.array([r["fc_c1"] - r["fc_wm"] for r in res[p]])
        print(f"\nmodel with {label(p)} people")
        print(f"   {'group':38s} {'samples':>8s} {'real offset':>12s} {'model offset':>13s} {'correlation':>12s}")
        for name, g in GROUPS:
            mask = ok & (np.ones(len(rows), bool) if g is None else (grp == g))[:, None]
            if mask.sum() < 5:
                continue
            ro, mo_ = real_off[mask], mo[mask]
            cor = float(np.corrcoef(ro, mo_)[0, 1]) if ro.std() > 0 and mo_.std() > 0 else float("nan")
            print(f"   {name:38s} {int(mask.sum()):8d} {ro.mean():+12.1f} {mo_.mean():+13.1f} {cor:12.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
