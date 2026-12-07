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
from demo_chain import forecast

OFF = st.CO2_OUTDOOR
T_OUT = 6
MAX_MISSING = 3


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
    ap.add_argument("--doors", nargs="+", default=["0,0", "1,0"])
    ap.add_argument("--open-below", type=float, default=400.0)
    ap.add_argument("--open-speed", type=float, nargs="+", default=[0.0, 0.5])
    ap.add_argument("--step", type=float, default=30.0, help="time between two forecasts [s]")
    ap.add_argument("--room", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="real_check.png")
    a = ap.parse_args()

    dev = torch.device(a.device)
    models, ck = load_members(a.tag, dev)
    assert ck["stations"] == [s.name for s in st.STATIONS], \
        f"the model has the stations {ck['stations']}, this run has {[s.name for s in st.STATIONS]} (set SENSOR_NO_DOORS=1?)"
    hist_len = ck.get("hist", 12)
    recs = readers.read_export_csv(a.csv, room_id=a.room)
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
                                   stations=stations_used)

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
                        doors = np.array([float(x) for x in dtext.split(",")], np.float32)
                        V = np.concatenate([V8, doors])
                        fc = forecast(models, xyz_a, hx.unsqueeze(0), hh.unsqueeze(0), V, people, hist_len).numpy()
                        pers = np.repeat(row["now"][:, None], T_OUT, 1)
                        ok = ~np.isnan(row["truth"])
                        # error of the MEAN over the stations (per step, over the stations that have a reading)
                        em, ep = [], []
                        for k in range(T_OUT):
                            v = ok[:, k]
                            if v.any():
                                em.append(abs(fc[v, k].mean() - row["truth"][v, k].mean()))
                                ep.append(abs(pers[v, k].mean() - row["truth"][v, k].mean()))
                        results.append({"t": row["t"], "mode": mode, "ospeed": ospeed, "people": people, "doors": dtext,
                                        "open": has_open, "n_missing": len(row["missing"]),
                                        "model": np.abs(fc - row["truth"])[ok].mean(), "pers": np.abs(pers - row["truth"])[ok].mean(),
                                        "model_m": float(np.mean(em)), "pers_m": float(np.mean(ep)),
                                        "fc3": float(np.nanmean(fc[:, -1])), "now": float(np.mean(row["now"]))})

    times_all = sorted({r["t"] for r in results})
    n_open = len({r["t"] for r in results if r["open"]})
    n_gap = len({r["t"] for r in results if r["n_missing"]})
    print(f"{len(times_all)} forecast times between {a.t_from} and {a.t_to} UTC ({skipped} without enough data), {len(models)} members, "
          f"open if distance < {a.open_below:g} mm")
    print(f"  with a window that counts as open: {n_open}; with at least one station missing: {n_gap}")
    print("  all error values: mean absolute error [ppm] over the next 3 min at the stations with a reading")
    print("  mode   open-speed  people  doors   |  times with an open window         |  all times")
    print("                                     |  n    model [ppm]  persistence [ppm] |  n    model [ppm]  persistence [ppm]")
    combos = sorted({(r["mode"], r["ospeed"], r["people"], r["doors"]) for r in results})
    for mode, ospeed, people, dtext in combos:
        sel = [r for r in results if (r["mode"], r["ospeed"], r["people"], r["doors"]) == (mode, ospeed, people, dtext)]
        # for the "ratio" mode the times without a gap are the same as in "drop", so they are added for a full comparison
        if mode == "ratio":
            sel = sel + [r for r in results if (r["mode"], r["ospeed"], r["people"], r["doors"]) == ("drop", ospeed, people, dtext)
                         and r["n_missing"] == 0]
        so = [r for r in sel if r["open"]]
        fmt = lambda x: (f"{len(x):4d}  {np.mean([r['model'] for r in x]):10.1f}  {np.mean([r['pers'] for r in x]):14.1f}"
                         if x else "   0           --              --")
        print(f"  {mode:5s}  {ospeed:9g}  {people:6g}  {dtext:5s}   |  {fmt(so)}  |  {fmt(sel)}")

    print("\n  error of the MEAN over the stations (station offsets do not count): mean absolute error [ppm] over the next 3 min")
    print("  mode   open-speed  people  doors   |  times with an open window         |  all times")
    for mode, ospeed, people, dtext in combos:
        sel = [r for r in results if (r["mode"], r["ospeed"], r["people"], r["doors"]) == (mode, ospeed, people, dtext)]
        if mode == "ratio":
            sel = sel + [r for r in results if (r["mode"], r["ospeed"], r["people"], r["doors"]) == ("drop", ospeed, people, dtext)
                         and r["n_missing"] == 0]
        so = [r for r in sel if r["open"]]
        fmt = lambda x: (f"{len(x):4d}  {np.mean([r['model_m'] for r in x]):10.1f}  {np.mean([r['pers_m'] for r in x]):14.1f}"
                         if x else "   0           --              --")
        print(f"  {mode:5s}  {ospeed:9g}  {people:6g}  {dtext:5s}   |  {fmt(so)}  |  {fmt(sel)}")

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
    ax.plot([(r["t"] - t0 + 180) / 60 for r in sel], [OFF + r["fc3"] for r in sel], "k-", lw=2.2,
            label=f"model, +3 min (mean of stations; {mode}, open speed {ospeed:g}, {people:g} people, doors {dtext})")
    ax.plot([(r["t"] - t0 + 180) / 60 for r in sel], [OFF + r["now"] for r in sel], "k:", lw=1.6, label="persistence, +3 min")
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
