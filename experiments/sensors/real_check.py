"""
First check of the sensor model on REAL sensor data (the CSV dump of the server, 6 window stations, no door stations yet).

For every 30 s of a time window the chain reads the last 6 minutes of the stations, forecasts the next 3 minutes at the
positions of the stations, and compares the forecast with the CO2 that the stations measured later. Persistence (the
CO2 of now stays) is given for comparison. The error is in ppm and counts the CO2 above the outdoor level (400 ppm).

What the model does not get from the dump, and what is assumed here (every assumption is an option):
  --people      number of people in the room (not measured). Several values can be given.
  --doors       door states "door1,door2" (no door stations yet). Several settings can be given, e.g. 0,0 1,0.
  --open-below  a window counts as open when its distance reading is smaller than this [mm]. On 3 Dec the readings fell
                to 80-160 mm while the CO2 dropped, and the closed value is about 750 mm. NOT confirmed by the sensor team.
The station ids 1-6 of the dump are taken as the windows W2..W7 (see stations.py).

Use the model of the 6 stations: SENSOR_NO_DOORS=1 python train_sensor.py ... --direction-blind --transitions --tag st_real6
and run this with the same SENSOR_NO_DOORS=1.

  SENSOR_NO_DOORS=1 python real_check.py --csv <dump.csv> --tag st_real6 --t-from "2026-12-03 14:30" --t-to "2026-12-03 14:50"
(times are UTC, as in the dump)
"""
import argparse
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


def utc(text):
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


def measured(recs_by_station, t, max_gap=180.0):
    """CO2 of one station at time t by linear interpolation between the two readings around t (NaN if they are too far apart)."""
    times, values = recs_by_station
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
    ap.add_argument("--people", type=float, nargs="+", default=[30.0, 45.0, 60.0])
    ap.add_argument("--doors", nargs="+", default=["0,0", "1,0"])
    ap.add_argument("--open-below", type=float, default=400.0)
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
    per = {}
    for s in st.STATIONS:
        rr = sorted((r for r in recs if r["station"] == s.id), key=lambda r: r["time"])
        per[s.id] = (np.array([r["time"] for r in rr]), np.array([r["co2"] for r in rr]))

    t0, t1 = utc(a.t_from), utc(a.t_to)
    times = np.arange(t0, t1 + 1e-6, a.step)
    results = []        # (t, people, doors, V, now, forecast, truth), arrays over stations x 6 steps
    for t in times:
        try:
            m = mapper.model_inputs(recs, t, a.people[0], max_gap=180.0, open_below=a.open_below, interp_gap=900.0)
        except ValueError:
            continue
        truth = np.array([[measured(per[s.id], t + 30.0 * k) for k in range(1, T_OUT + 1)] for s in st.STATIONS]) - OFF
        now = m["hist"][:, -1]
        if np.isnan(truth).all():
            continue
        xyz = torch.tensor(m["xyz"])
        for people in a.people:
            for dtext in a.doors:
                doors = np.array([float(x) for x in dtext.split(",")], np.float32)
                V = np.concatenate([m["V"], doors])
                fc = forecast(models, xyz, xyz.unsqueeze(0), torch.tensor(m["hist"]).unsqueeze(0), V, people, hist_len).numpy()
                results.append((t, people, dtext, m["V"], now, fc, truth))
    if not results:
        print("no forecast could be made: not enough data in this time window")
        return

    def errors(sel):
        mae_m, mae_p, l2_m, l2_p = [], [], [], []
        for _, _, _, _, now, fc, truth in sel:
            ok = ~np.isnan(truth)
            pers = np.repeat(now[:, None], T_OUT, 1)
            mae_m.append(np.abs(fc - truth)[ok].mean())
            mae_p.append(np.abs(pers - truth)[ok].mean())
            l2_m.append(np.linalg.norm((fc - truth)[ok]) / max(np.linalg.norm(truth[ok]), 1e-6))
            l2_p.append(np.linalg.norm((pers - truth)[ok]) / max(np.linalg.norm(truth[ok]), 1e-6))
        return np.mean(mae_m), np.mean(mae_p), 100 * np.mean(l2_m), 100 * np.mean(l2_p), len(sel)

    n_t = len({r[0] for r in results})
    print(f"{n_t} forecast times between {a.t_from} and {a.t_to} UTC, {len(models)} members, open if distance < {a.open_below:g} mm")
    print("  people  doors    error of the model [ppm]   persistence [ppm]   model [%]   persistence [%]")
    for people in a.people:
        for dtext in a.doors:
            sel = [r for r in results if r[1] == people and r[2] == dtext]
            mm, mp, lm, lp, n = errors(sel)
            print(f"  {people:6g}  {dtext:5s}   {mm:16.1f}   {mp:22.1f}   {lm:11.1f}   {lp:11.1f}   (n = {n})")
    opened = sorted({(round(float(r[0]) - t0), tuple(int(x) for x in np.nonzero(r[3])[0] + 1)) for r in results if r[3].any()})
    print("\nforecast times with an open window (seconds after the start, windows W1..W8 with a speed above 0 in the model input):")
    print("  ", opened[:20] if opened else "none")

    # figure for the first setting: station values, forecasts at +3 min, persistence
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    people, dtext = a.people[0], a.doors[0]
    sel = [r for r in results if r[1] == people and r[2] == dtext]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, s in enumerate(st.STATIONS):
        tt = per[s.id][0]
        k = (tt >= t0 - 360) & (tt <= t1 + 200)
        ax.plot((tt[k] - t0) / 60, per[s.id][1][k], lw=0.9, label=s.name)
    ax.plot([(r[0] - t0 + 180) / 60 for r in sel], [OFF + np.nanmean(r[5][:, 5]) for r in sel], "k-", lw=2.2,
            label=f"model, +3 min (mean of stations; {people:g} people, doors {dtext})")
    ax.plot([(r[0] - t0 + 180) / 60 for r in sel], [OFF + np.nanmean(r[4]) for r in sel], "k:", lw=1.6,
            label="persistence, +3 min")
    ax.set_xlabel(f"minutes after {a.t_from} UTC")
    ax.set_ylabel("CO2 [ppm]")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(a.out, dpi=120)
    print("figure:", a.out)


if __name__ == "__main__":
    main()
