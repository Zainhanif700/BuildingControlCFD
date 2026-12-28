"""
First check of the sensor model on REAL sensor data (the CSV dump of the server, 6 window stations, no door stations yet).

For every 30 s of a time window the chain reads the last 6 minutes of the stations, forecasts the next 3 minutes at the
positions of the stations, and compares the forecast with the CO2 that the stations measured later. Persistence (the
CO2 of now stays) is given for comparison. The error is in ppm and counts the CO2 above the outdoor level (400 ppm).
It is counted at the stations that have a reading at the time of the forecast.

What the dump does not give, and what is assumed here (every assumption is an option):
  --people      number of people in the room (not measured). Several values can be given.
  --doors       door states "door1,door2" (no door stations yet). Several settings can be given, e.g. 0,0 1,0.
  --open-below  a window counts as open when its distance reading is smaller than this [mm]. On 3 Dec the readings fell
                to 80-160 mm while the CO2 dropped, and the closed value is about 750 mm. NOT confirmed by the sensor team.
  --open-speed  speed [m/s] given to a window that counts as open (0 = use the measured speed). At the open windows of
                3 Dec the speed sensors showed about 0 m/s, so with 0 the model would see closed windows.
  --calibrate-from / --calibrate-to  a quiet time window (UTC, e.g. the early morning of the same day, empty room). Every
                station is shifted so that its median in this window equals the median of all stations (a test of the
                differences between the stations).
Two baselines are given: persistence (the CO2 of now stays) and persistence with trend (now + slope of the last 3 min).
Stations with a gap (no reading near the forecast time) are handled in two ways, both tested:
  drop   the station is left out of the model input
  ratio  its history is rebuilt from the other stations: (CO2 above outdoor) = ratio * (mean of the others), with the ratio
         taken as the median of the 8 hours before. Up to 3 stations may be missing.
The station ids 1-6 of the dump are taken as the windows W2..W7 (see stations.py).

Use the model of the 6 stations: SENSOR_NO_DOORS=1 python train_sensor.py ... --direction-blind --transitions --tag st_real6
and run this with the same SENSOR_NO_DOORS=1.

  SENSOR_NO_DOORS=1 python real_check.py --csv <dump.csv> --tag st_real6 --t-from "2026-12-03 14:20" --t-to "2026-12-03 15:10"
(times are UTC, as in the dump)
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
from demo_chain import forecast, T_OUT      # T_OUT: number of 30 s steps that are forecast (6 = 3 min; SENSOR_T_OUT sets it)

OFF = st.CO2_OUTDOOR
MAX_MISSING = 3


def door_vector(text, base):
    """Door states of a setting: "0,1" is fixed; "measured" takes them from the door stations (8-station setup)."""
    if text == "measured":
        return np.asarray(base["doors"], np.float32)
    return np.array([float(x) for x in text.split(",")], np.float32)


def pl(people):
    """people as text; -1 marks the automatic setting (--auto)"""
    return "auto" if people < 0 else f"{people:g}"


def utc(text):
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


def interp(times, values, t, max_gap=180.0):
    """Value at time t by linear interpolation between the two readings around t (NaN if they are too far apart)."""
    j = int(np.searchsorted(times, t))
    if j == 0 or j >= len(times) or times[j] - times[j - 1] > max_gap:
        return np.nan
    w = (t - times[j - 1]) / (times[j] - times[j - 1])
    return (1 - w) * values[j - 1] + w * values[j]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="CSV dump of the server")
    ap.add_argument("--tag", required=True, help="sensor model of the 6 stations in checkpoints/")
    ap.add_argument("--t-from", required=True)
    ap.add_argument("--t-to", required=True)
    ap.add_argument("--people", type=float, nargs="+", default=[45.0])
    ap.add_argument("--doors", nargs="+", default=["0,0", "1,0"],
                    help='door states as "left,right" (1 open, 0 closed), or "measured": from the door stations '
                         '(only with the 8-station model; without SENSOR_NO_DOORS=1)')
    ap.add_argument("--open-below", type=float, default=400.0)
    ap.add_argument("--open-speed", type=float, nargs="+", default=[0.0, 0.5])
    ap.add_argument("--calibrate-from", default=None)
    ap.add_argument("--calibrate-to", default=None)
    ap.add_argument("--step", type=float, default=30.0, help="time between two forecasts [s]")
    ap.add_argument("--room", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="real_check.png")
    ap.add_argument("--save-rows", default=None,
                    help="save the forecasts of the first setting (mode drop, first open-speed, people and doors) as .npz "
                         "for real_correct.py")
    ap.add_argument("--save-which", default="fixed", choices=["fixed", "auto"],
                    help="which setting --save-rows saves: the first fixed one, or the automatic one (--auto)")
    ap.add_argument("--auto", action="store_true",
                    help="also run a setting where people and doors are chosen from the past at every forecast time")
    ap.add_argument("--auto-people", type=float, nargs="+", default=[0.0, 10.0, 20.0, 35.0, 50.0, 70.0])
    ap.add_argument("--auto-doors", nargs="+", default=["0,0", "1,0", "0,1", "1,1"])
    ap.add_argument("--auto-back", type=float, nargs="+", default=[180.0, 360.0],
                    help="how far back [s] the past forecasts are that are compared with the measurements")
    a = ap.parse_args()

    dev = torch.device(a.device)
    models, ck = load_members(a.tag, dev)
    assert ck["stations"] == [s.name for s in st.STATIONS], \
        f"the model has the stations {ck['stations']}, this run has {[s.name for s in st.STATIONS]} (set SENSOR_NO_DOORS=1?)"
    hist_len = ck.get("hist", 12)
    recs = readers.read_export_csv(a.csv, room_id=a.room)
    if a.calibrate_from and a.calibrate_to:
        c0, c1 = utc(a.calibrate_from), utc(a.calibrate_to)
        med = {s.id: np.median([r["co2"] for r in recs if r["station"] == s.id and c0 <= r["time"] <= c1] or [np.nan])
               for s in st.STATIONS}
        ref = np.nanmedian(list(med.values()))
        shift = {sid: (m - ref) if not np.isnan(m) else 0.0 for sid, m in med.items()}
        print("calibration window", a.calibrate_from, "-", a.calibrate_to, "UTC; shift of each station [ppm]:",
              {sid: round(float(v), 1) for sid, v in shift.items()})
        for r in recs:
            r["co2"] -= shift.get(r["station"], 0.0)
    by = {}
    for s in st.STATIONS:
        rr = sorted((r for r in recs if r["station"] == s.id), key=lambda r: r["time"])
        by[s.id] = {"recs": rr, "t": np.array([r["time"] for r in rr]), "c": np.array([r["co2"] for r in rr])}

    def window(sid, t, back=1500.0):
        b = by[sid]
        lo, hi = bisect.bisect_left(b["t"], t - back), bisect.bisect_right(b["t"], t + 1e-6)
        return b["recs"][lo:hi]

    def map_inputs(t, stations_used):
        flat = [r for s in stations_used for r in window(s.id, t)]
        return mapper.model_inputs(flat, t, 1.0, max_gap=180.0, open_below=a.open_below, interp_gap=900.0,
                                   stations=stations_used, n_hist=hist_len)

    def ratio_of(s, avail, t):
        """median of (CO2 of station s above outdoor) / (mean of the available stations above outdoor) over the 8 hours before t"""
        out = []
        for g in np.arange(t - 28800.0, t - 400.0, 120.0):
            own = interp(by[s.id]["t"], by[s.id]["c"], g)
            oth = [interp(by[o.id]["t"], by[o.id]["c"], g) for o in avail]
            if np.isnan(own) or np.isnan(oth).any():
                continue
            m = np.mean(oth) - OFF
            if m > 20.0:
                out.append((own - OFF) / m)
        return float(np.median(out)) if len(out) >= 10 else None

    t0, t1 = utc(a.t_from), utc(a.t_to)
    rows = []       # one entry per forecast time and mode, with the pieces to evaluate
    skipped = 0
    for t in np.arange(t0, t1 + 1e-6, a.step):
        avail, missing = [], []
        for s in st.STATIONS:
            try:
                map_inputs(t, [s])
                avail.append(s)
            except ValueError:
                missing.append(s)
        if not avail or len(missing) > MAX_MISSING:
            skipped += 1
            continue
        base = map_inputs(t, avail)
        truth = np.array([[interp(by[s.id]["t"], by[s.id]["c"], t + 30.0 * k) for k in range(1, T_OUT + 1)]
                          for s in avail]) - OFF
        now = base["hist"][:, -1]
        if np.isnan(truth).all():
            skipped += 1
            continue
        hist6, ok6 = None, True
        if missing:
            hist6 = np.zeros((len(st.STATIONS), base["hist"].shape[1]), np.float32)
            ids = [s.id for s in avail]
            for i, s in enumerate(st.STATIONS):
                if s.id in ids:
                    hist6[i] = base["hist"][ids.index(s.id)]
            mean_av = base["hist"].mean(0)
            for s in missing:
                r = ratio_of(s, avail, t)
                if r is None:
                    ok6 = False
                    break
                hist6[[x.id for x in st.STATIONS].index(s.id)] = r * mean_av
        rows.append({"t": t, "avail": avail, "missing": missing, "base": base, "truth": truth, "now": now,
                     "hist6": hist6 if ok6 else None})
    if not rows:
        print("no forecast could be made: not enough data in this time window")
        return

    xyz_all = torch.tensor(np.array([[s.x, s.y, s.z] for s in st.STATIONS], np.float32))
    results = []
    for row in rows:
        base = row["base"]
        has_open = bool(base["open"].any())
        xyz_a = torch.tensor(base["xyz"])
        for mode in ("drop", "ratio"):
            if mode == "ratio" and not row["missing"]:
                continue                        # nothing to rebuild: same as "drop"
            if mode == "ratio" and row["hist6"] is None:
                continue
            hx = xyz_a if mode == "drop" else xyz_all
            hh = torch.tensor(base["hist"] if mode == "drop" else row["hist6"])
            for ospeed in a.open_speed:
                V8 = np.where(base["open"] > 0, np.maximum(base["V"], ospeed), 0.0) if ospeed > 0 else base["V"]
                for people in a.people:
                    for dtext in a.doors:
                        doors = door_vector(dtext, base)
                        V = np.concatenate([V8, doors])
                        fc = forecast(models, xyz_a, hx.unsqueeze(0), hh.unsqueeze(0), V, people, hist_len).numpy()
                        pers = np.repeat(row["now"][:, None], T_OUT, 1)
                        slope = (base["hist"][:, -1] - base["hist"][:, -7]) / 6.0           # ppm per 30 s over the last 3 min
                        trend = row["now"][:, None] + slope[:, None] * np.arange(1, T_OUT + 1)[None, :]
                        ok = ~np.isnan(row["truth"])
                        # error of the MEAN over the stations (per step, over the stations that have a reading)
                        em, ep, et = [], [], []
                        fo, po, tro, tto = (np.full(T_OUT, np.nan) for _ in range(4))      # per step, for real_correct.py
                        for k in range(T_OUT):
                            v = ok[:, k]
                            if v.any():
                                em.append(abs(fc[v, k].mean() - row["truth"][v, k].mean()))
                                ep.append(abs(pers[v, k].mean() - row["truth"][v, k].mean()))
                                et.append(abs(trend[v, k].mean() - row["truth"][v, k].mean()))
                                fo[k], po[k], tro[k], tto[k] = (fc[v, k].mean(), pers[v, k].mean(), trend[v, k].mean(),
                                                                row["truth"][v, k].mean())
                        results.append({"t": row["t"], "mode": mode, "ospeed": ospeed, "people": people, "doors": dtext,
                                        "open": has_open, "n_missing": len(row["missing"]),
                                        "model": np.abs(fc - row["truth"])[ok].mean(), "pers": np.abs(pers - row["truth"])[ok].mean(),
                                        "model_m": float(np.mean(em)), "pers_m": float(np.mean(ep)), "trend_m": float(np.mean(et)),
                                        "trend": np.abs(trend - row["truth"])[ok].mean(),
                                        "tm": np.nanmean(np.where(ok, row["truth"], np.nan), axis=0) + OFF,
                                        "fm": fc.mean(0) + OFF, "pm": float(row["now"].mean()) + OFF,
                                        "trm": trend.mean(0) + OFF,
                                        "fc3": float(np.nanmean(fc[:, -1])), "now": float(np.mean(row["now"])),
                                        "fo": fo, "po": po, "tro": tro, "tto": tto})

    if a.auto:
        # People and doors are not measured. Here both are chosen at every forecast time from the PAST only: the model is run
        # from the forecast times 3 and 6 min ago with every candidate (people, doors); the candidate whose forecast matched
        # what the stations then measured best is used for the forecast now. Mode drop, first open-speed.
        cands = [(n, d) for n in a.auto_people for d in a.auto_doors]
        ospeed = a.open_speed[0]

        def mean_err(fc, truth, kmax):
            """error of the past forecast over the steps that are already in the past now (kmax steps: the forecast was made
            `back` seconds ago; with a horizon longer than that, later steps would use readings from the future)"""
            e = []
            for k in range(min(T_OUT, kmax)):
                v = ~np.isnan(truth[:, k])
                if v.any():
                    e.append(abs(fc[v, k].mean() - truth[v, k].mean()))
            return float(np.mean(e)) if e else np.nan

        cf = {}
        for row in rows:
            base = row["base"]
            xyz_a = torch.tensor(base["xyz"])
            hh = torch.tensor(base["hist"]).unsqueeze(0)
            V8 = np.where(base["open"] > 0, np.maximum(base["V"], ospeed), 0.0) if ospeed > 0 else base["V"]
            cf[round(float(row["t"]), 3)] = {
                (n, d): forecast(models, xyz_a, xyz_a.unsqueeze(0), hh,
                                 np.concatenate([V8, door_vector(d, base)]), n, hist_len).numpy()
                for (n, d) in cands}
        by_t = {round(float(row["t"]), 3): row for row in rows}
        last = (20.0, "0,0") if (20.0, "0,0") in cands else cands[0]
        chosen = []
        for row in rows:
            t = float(row["t"])
            score, used = {c: 0.0 for c in cands}, 0
            for back in a.auto_back:
                tp = round(t - back, 3)
                if tp in by_t:
                    for c in cands:
                        e = mean_err(cf[tp][c], by_t[tp]["truth"], int(round(back / 30.0)))
                        score[c] += 0.0 if np.isnan(e) else e
                    used += 1
            best = min(cands, key=lambda c: score[c]) if used else last
            last = best
            chosen.append(best)
            fc = cf[round(t, 3)][best]
            base = row["base"]
            pers = np.repeat(row["now"][:, None], T_OUT, 1)
            slope = (base["hist"][:, -1] - base["hist"][:, -7]) / 6.0
            trend = row["now"][:, None] + slope[:, None] * np.arange(1, T_OUT + 1)[None, :]
            ok = ~np.isnan(row["truth"])
            em, ep, et = [], [], []
            fo, po, tro, tto = (np.full(T_OUT, np.nan) for _ in range(4))
            for k in range(T_OUT):
                v = ok[:, k]
                if v.any():
                    em.append(abs(fc[v, k].mean() - row["truth"][v, k].mean()))
                    ep.append(abs(pers[v, k].mean() - row["truth"][v, k].mean()))
                    et.append(abs(trend[v, k].mean() - row["truth"][v, k].mean()))
                    fo[k], po[k], tro[k], tto[k] = (fc[v, k].mean(), pers[v, k].mean(), trend[v, k].mean(),
                                                    row["truth"][v, k].mean())
            results.append({"t": row["t"], "mode": "drop", "ospeed": ospeed, "people": -1.0, "doors": "auto",
                            "open": bool(base["open"].any()), "n_missing": len(row["missing"]),
                            "model": np.abs(fc - row["truth"])[ok].mean(), "pers": np.abs(pers - row["truth"])[ok].mean(),
                            "model_m": float(np.mean(em)), "pers_m": float(np.mean(ep)), "trend_m": float(np.mean(et)),
                            "trend": np.abs(trend - row["truth"])[ok].mean(),
                            "tm": np.nanmean(np.where(ok, row["truth"], np.nan), axis=0) + OFF,
                            "fm": fc.mean(0) + OFF, "pm": float(row["now"].mean()) + OFF, "trm": trend.mean(0) + OFF,
                            "fc3": float(np.nanmean(fc[:, -1])), "now": float(np.mean(row["now"])),
                            "fo": fo, "po": po, "tro": tro, "tto": tto})
        print("auto: chosen people (share of the forecast times): " +
              ", ".join(f"{n:g} {100 * np.mean([c[0] == n for c in chosen]):.0f} %" for n in a.auto_people))
        print("auto: chosen doors: " + ", ".join(f"{d} {100 * np.mean([c[1] == d for c in chosen]):.0f} %" for d in a.auto_doors))

    if a.save_rows:
        key = ("drop", a.open_speed[0], -1.0, "auto") if a.save_which == "auto" else \
              ("drop", a.open_speed[0], a.people[0], a.doors[0])
        sel = [r for r in results if (r["mode"], r["ospeed"], r["people"], r["doors"]) == key]
        np.savez(a.save_rows, t=np.array([r["t"] for r in sel]), open=np.array([r["open"] for r in sel]),
                 fo=np.array([r["fo"] for r in sel]), po=np.array([r["po"] for r in sel]),
                 tro=np.array([r["tro"] for r in sel]), tto=np.array([r["tto"] for r in sel]),
                 # the values of the warning test as printed here (in ppm, all stations; real_warn.py reads them)
                 pm=np.array([r["pm"] for r in sel]), tm=np.array([r["tm"] for r in sel]),
                 fm=np.array([r["fm"] for r in sel]), trm=np.array([r["trm"] for r in sel]))
        print(f"saved {len(sel)} forecast times (mode drop, open-speed {key[1]:g}, {pl(key[2])} people, doors {key[3]}) to {a.save_rows}")

    times_all = sorted({r["t"] for r in results})
    n_open = len({r["t"] for r in results if r["open"]})
    n_gap = len({r["t"] for r in results if r["n_missing"]})
    print(f"{len(times_all)} forecast times between {a.t_from} and {a.t_to} UTC ({skipped} without enough data), {len(models)} members, "
          f"open if distance < {a.open_below:g} mm")
    print(f"  with a window that counts as open: {n_open}; with at least one station missing: {n_gap}")
    print(f"  all error values: mean absolute error [ppm] over the next {T_OUT / 2:g} min at the stations with a reading")
    print("  mode   open-speed  people  doors   |  times with an open window         |  all times")
    print("                                     |  n    model  persistence  trend [ppm]  |  n    model  persistence  trend [ppm]")
    combos = sorted({(r["mode"], r["ospeed"], r["people"], r["doors"]) for r in results})
    for mode, ospeed, people, dtext in combos:
        sel = [r for r in results if (r["mode"], r["ospeed"], r["people"], r["doors"]) == (mode, ospeed, people, dtext)]
        # for the "ratio" mode the times without a gap are the same as in "drop", so they are added for a full comparison
        if mode == "ratio":
            sel = sel + [r for r in results if (r["mode"], r["ospeed"], r["people"], r["doors"]) == ("drop", ospeed, people, dtext)
                         and r["n_missing"] == 0]
        so = [r for r in sel if r["open"]]
        fmt = lambda x: (f"{len(x):4d}  {np.mean([r['model'] for r in x]):6.1f}  {np.mean([r['pers'] for r in x]):9.1f}"
                         f"  {np.mean([r['trend'] for r in x]):6.1f}" if x else "   0      --         --      --")
        print(f"  {mode:5s}  {ospeed:9g}  {pl(people):>6s}  {dtext:5s}   |  {fmt(so)}  |  {fmt(sel)}")

    print(f"\n  error of the MEAN over the stations (station offsets do not count): mean absolute error [ppm] over the next {T_OUT / 2:g} min")
    print("  mode   open-speed  people  doors   |  times with an open window         |  all times")
    for mode, ospeed, people, dtext in combos:
        sel = [r for r in results if (r["mode"], r["ospeed"], r["people"], r["doors"]) == (mode, ospeed, people, dtext)]
        if mode == "ratio":
            sel = sel + [r for r in results if (r["mode"], r["ospeed"], r["people"], r["doors"]) == ("drop", ospeed, people, dtext)
                         and r["n_missing"] == 0]
        so = [r for r in sel if r["open"]]
        fmt = lambda x: (f"{len(x):4d}  {np.mean([r['model_m'] for r in x]):6.1f}  {np.mean([r['pers_m'] for r in x]):9.1f}"
                         f"  {np.mean([r['trend_m'] for r in x]):6.1f}" if x else "   0      --         --      --")
        print(f"  {mode:5s}  {ospeed:9g}  {pl(people):>6s}  {dtext:5s}   |  {fmt(so)}  |  {fmt(sel)}")

    # warning test: the station mean passes the limit within the next 3 min (as in the thesis: real = the mean of the next
    # 3 min reaches the limit; the warning is given when the forecast maximum reaches limit - margin)
    LIMITS, MARGINS = (700.0, 800.0, 1000.0), (0.0, 25.0)

    def warn_counts(sel, pred_of, limit, margin, below_only):
        real = found = fa = 0
        for r in sel:
            if np.isnan(r["tm"]).all() or (below_only and r["pm"] >= limit):
                continue
            is_real = bool(np.nanmax(r["tm"]) >= limit)
            warn = bool(pred_of(r) >= limit - margin)
            real += is_real
            found += is_real and warn
            fa += (not is_real) and warn
        return real, found, fa

    def episodes(sel, pred_of, limit, margin, below_only):
        """Same test, but counted as separate events: checks that follow each other without a gap are one event. Returns
        (real events, real events with a warning in them, false-alarm episodes, longest false-alarm episode in minutes)."""
        runs = {"real": [], "fa": []}
        cur, cur_flag, last_t = None, False, None
        for r in sorted(sel, key=lambda r: r["t"]):
            if np.isnan(r["tm"]).all() or (below_only and r["pm"] >= limit):
                cur = None
                continue
            is_real = bool(np.nanmax(r["tm"]) >= limit)
            warn = bool(pred_of(r) >= limit - margin)
            kind = "real" if is_real else ("fa" if warn else None)
            joined = cur == kind and last_t is not None and r["t"] - last_t <= 1.5 * a.step
            if kind and not joined:
                runs[kind].append([0, False])
            if kind:
                runs[kind][-1][0] += 1
                runs[kind][-1][1] = runs[kind][-1][1] or warn
            cur, last_t = kind, r["t"]
        longest = max([n for n, _ in runs["fa"]], default=0) * a.step / 60.0
        return len(runs["real"]), sum(1 for _, w in runs["real"] if w), len(runs["fa"]), longest

    base_sel = [r for r in results if (r["mode"], r["ospeed"], r["people"], r["doors"]) == combos[0] and r["mode"] == "drop"]
    print(f"\nwarning: the station mean passes the limit within {T_OUT / 2:g} min. Each cell: found of real cases / false alarms.")
    print("  'all' counts every forecast time; 'now below' only the times where the mean is below the limit at the forecast time.")
    for limit in LIMITS:
        nr = warn_counts(base_sel, lambda r: -1e9, limit, 0.0, False)[0]
        nb = warn_counts(base_sel, lambda r: -1e9, limit, 0.0, True)[0]
        print(f"\n  limit {limit:g} ppm:{len(base_sel)} forecast times, {nr} real cases, {nb} of them with the mean below the limit now")
        print("    predictor                                     all m=0     all m=25    now below m=0   now below m=25")
        rows_w = [("persistence (mean stays)", base_sel, lambda r: r["pm"]),
                  ("trend (now + slope of 3 min)", base_sel, lambda r: float(np.nanmax(r["trm"])))]
        for mode, ospeed, people, dtext in combos:
            sel = [r for r in results if (r["mode"], r["ospeed"], r["people"], r["doors"]) == (mode, ospeed, people, dtext)]
            if mode == "ratio":
                sel = sel + [r for r in results if (r["mode"], r["ospeed"], r["people"], r["doors"]) == ("drop", ospeed, people, dtext)
                             and r["n_missing"] == 0]
            rows_w.append((f"model {mode}, speed {ospeed:g}, {pl(people)} people, doors {dtext}", sel, lambda r: float(np.nanmax(r["fm"]))))
        for name, sel, pf in rows_w:
            cells = []
            for below in (False, True):
                for m in MARGINS:
                    n_real, found, fa = warn_counts(sel, pf, limit, m, below)
                    cells.append(f"{found:4d}/{n_real:<4d} {fa:4d}")
            print(f"    {name:44s}  " + "   ".join(cells))
        print("    best margin per predictor, only times with the mean below the limit now: the margin with the fewest false alarms")
        print("    that still finds at least 85 % of the real cases (chosen on the same samples, so the numbers are optimistic)")
        for name, sel, pf in rows_w:
            best = None
            for m in np.arange(-50.0, 100.1, 5.0):
                n_real, found, fa = warn_counts(sel, pf, limit, float(m), True)
                if n_real == 0:
                    continue
                key = (0 if found / n_real >= 0.85 else 1, fa if found / n_real >= 0.85 else -found, abs(m))
                if best is None or key < best[0]:
                    best = (key, float(m), found, n_real, fa)
            if best:
                ev, evf, fae, fal = episodes(sel, pf, limit, best[1], True)
                print(f"      {name:44s}  margin {best[1]:5.0f} ppm: found {best[2]}/{best[3]}, false alarms {best[4]}"
                      f"   | as events: {evf}/{ev} real events found, {fae} false-alarm episodes (longest {fal:.1f} min)")

    # figure for the first "ratio" (else "drop") setting with the first open speed that is above 0: station values, forecasts, persistence
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    first = combos[-1] if any(c[0] == "ratio" for c in combos) else combos[0]
    mode, ospeed, people, dtext = first
    sel = [r for r in results if (r["mode"], r["ospeed"], r["people"], r["doors"]) == first]
    sel += [r for r in results if mode == "ratio" and (r["mode"], r["ospeed"], r["people"], r["doors"]) == ("drop", ospeed, people, dtext)
            and r["n_missing"] == 0]
    sel.sort(key=lambda r: r["t"])
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for s in st.STATIONS:
        tt, cc = by[s.id]["t"], by[s.id]["c"]
        k = (tt >= t0 - 360) & (tt <= t1 + 200)
        ax.plot((tt[k] - t0) / 60, cc[k], lw=0.9, label=s.name)
    ax.plot([(r["t"] - t0 + 30 * T_OUT) / 60 for r in sel], [OFF + r["fc3"] for r in sel], "k-", lw=2.2,
            label=f"model, +{T_OUT / 2:g} min (mean of stations; {mode}, open speed {ospeed:g}, {pl(people)} people, doors {dtext})")
    ax.plot([(r["t"] - t0 + 30 * T_OUT) / 60 for r in sel], [OFF + r["now"] for r in sel], "k:", lw=1.6,
            label=f"persistence, +{T_OUT / 2:g} min")
    for r in sel:
        if r["open"]:
            ax.axvline((r["t"] - t0) / 60, color="grey", alpha=0.15, lw=3)
    ax.set_xlabel(f"minutes after {a.t_from} UTC (grey: a window counts as open)")
    ax.set_ylabel("CO2 [ppm]")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(a.out, dpi=120)
    print("figure:", a.out)


if __name__ == "__main__":
    main()
