"""
Leave-one-station-out test on REAL sensor data: can the model estimate the CO2 at a place WITHOUT a sensor?

One real station is hidden. The model gets only the other five stations and has to forecast the next 3 minutes at the
position of the hidden station. The forecast is compared with what the hidden station really measured. The model is
tested against what one can do without a model at a place with no sensor:
  others (now)        the mean of the other stations stays
  others + trend      the mean of the other stations now + its slope of the last 3 min
  nearest (now)       the nearest other station stays
  own (reference)     the hidden station itself stays. This is NOT possible without a sensor. It only shows the size of the
                      change that has to be forecast.
The model is run with fixed people and doors (45 / 20 / 0 people, doors 0,0) and with the automatic setting of real_check.py
--auto (people and doors chosen from the past, using only the other five stations). All stations are shifted so that
their medians in a quiet time window are equal (as in real_check.py).

  SENSOR_NO_DOORS=1 python real_loso.py --csv <dump.csv> --tag st_real6 --t-from "2026-12-04 06:00" --t-to "2026-12-04 18:00" \
        --calibrate-from "2026-12-04 02:00" --calibrate-to "2026-12-04 05:00" --save day.npz
  python real_loso.py --summary day1.npz day2.npz ...        pools the days
Times are UTC, as in the dump. The model is the 6-station model (no door stations yet).
"""
import argparse
import bisect
import os

import numpy as np
import torch

import stations as st
import readers
import mapper
from diagnose_sensor import load_members
from demo_chain import forecast
from real_check import utc, interp, T_OUT, door_vector

OFF = st.CO2_OUTDOOR
FIXED = [(45.0, "0,0"), (20.0, "0,0"), (0.0, "0,0")]
NAMES = ["model auto", "model 45 people", "model 20 people", "model 0 people", "others (now)", "others + trend",
         "nearest (now)", "own (reference)"]


def summary(files):
    days = {}
    for f in files:
        z = np.load(f)
        days[os.path.basename(f)] = {"station": z["station"], **{n: z["err_" + n.replace(" ", "_")] for n in NAMES}}
    print(f"mean absolute error [ppm] of the CO2 at the hidden station over the next {T_OUT / 2:g} min (offsets between the stations removed)")
    print(f"{'day':16s} {'samples':>8s} " + " ".join(f"{n:>16s}" for n in NAMES))
    pooled = {n: [] for n in NAMES}
    by_station = {}
    for day, d in days.items():
        ok = ~np.isnan(d["own (reference)"])
        print(f"{day[:16]:16s} {int(ok.sum()):8d} " + " ".join(f"{np.nanmean(d[n][ok]):16.2f}" for n in NAMES))
        for n in NAMES:
            pooled[n].append(d[n][ok])
        for s in np.unique(d["station"]):
            m = ok & (d["station"] == s)
            for n in NAMES:
                by_station.setdefault(int(s), {}).setdefault(n, []).append(d[n][m])
    print(f"{'all days':16s} {sum(len(x) for x in pooled['own (reference)']):8d} " +
          " ".join(f"{np.nanmean(np.concatenate(pooled[n])):16.2f}" for n in NAMES))
    print("\nper hidden station (all days):")
    for s in sorted(by_station):
        print(f"  station {s}      " + " ".join(f"{np.nanmean(np.concatenate(by_station[s][n])):16.2f}" for n in NAMES))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", nargs="+", default=None, help="pool the .npz files of several days and print the table")
    ap.add_argument("--csv")
    ap.add_argument("--tag")
    ap.add_argument("--t-from")
    ap.add_argument("--t-to")
    ap.add_argument("--calibrate-from", default=None)
    ap.add_argument("--calibrate-to", default=None)
    ap.add_argument("--step", type=float, default=60.0, help="time between two forecasts [s]")
    ap.add_argument("--auto-people", type=float, nargs="+", default=[0.0, 10.0, 20.0, 35.0, 45.0, 70.0])
    ap.add_argument("--auto-doors", nargs="+", default=["0,0", "1,0", "0,1", "1,1"])
    ap.add_argument("--auto-back", type=float, nargs="+", default=[180.0, 360.0])
    ap.add_argument("--open-below", type=float, default=400.0)
    ap.add_argument("--room", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save", default=None, help="save the errors of this day as .npz (for --summary)")
    a = ap.parse_args()
    if a.summary:
        summary(a.summary)
        return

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
        print("shift of each station [ppm]:", {sid: round(float(v), 1) for sid, v in shift.items()})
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

    cands = [(n, d) for n in a.auto_people for d in a.auto_doors]
    fixed = FIXED if "0,0" in a.auto_doors else [(n, a.auto_doors[0]) for n, _ in FIXED]   # 8-station run: --auto-doors measured
    for c in fixed:
        assert c in cands, f"fixed setting {c} is not in the candidate list"
    t0, t1 = utc(a.t_from), utc(a.t_to)
    grid = np.arange(t0, t1 + 1e-6, a.step)
    out = {n: [] for n in NAMES}
    who = []
    for h in st.STATIONS:
        others = [s for s in st.STATIONS if s.id != h.id]
        xyz_o = torch.tensor(np.array([[s.x, s.y, s.z] for s in others], np.float32))
        xyz_q = torch.cat([xyz_o, torch.tensor([[h.x, h.y, h.z]], dtype=torch.float32)])
        near = int(np.argmin([(s.x - h.x) ** 2 + (s.y - h.y) ** 2 for s in others]))
        rows = {}
        for t in grid:
            try:
                flat = [r for s in others for r in window(s.id, t)]
                base = mapper.model_inputs(flat, t, 1.0, max_gap=180.0, open_below=a.open_below, interp_gap=900.0,
                                           stations=others)
            except ValueError:
                continue
            truth = np.array([[interp(by[s.id]["t"], by[s.id]["c"], t + 30.0 * k) for k in range(1, T_OUT + 1)]
                              for s in others + [h]]) - OFF
            if np.isnan(truth[-1]).all():
                continue
            hh = torch.tensor(base["hist"]).unsqueeze(0)
            fcs = {c: forecast(models, xyz_q, xyz_o.unsqueeze(0), hh,
                               np.concatenate([base["V"], door_vector(c[1], base)]),
                               c[0], hist_len).numpy() for c in cands}
            rows[round(float(t), 3)] = {"base": base, "truth": truth, "fcs": fcs,
                                        "own": interp(by[h.id]["t"], by[h.id]["c"], t) - OFF}

        def station_mean_err(fc5, truth5, kmax):
            """only the steps that are already in the past now (see real_check.py: no readings from the future)"""
            e = []
            for k in range(min(T_OUT, kmax)):
                v = ~np.isnan(truth5[:, k])
                if v.any():
                    e.append(abs(fc5[v, k].mean() - truth5[v, k].mean()))
            return float(np.mean(e)) if e else np.nan

        def mae(pred, truth_h):
            v = ~np.isnan(truth_h)
            return float(np.mean(np.abs(pred[v] - truth_h[v]))) if v.any() else np.nan

        last = fixed[0]
        for tk, row in rows.items():
            score, used = {c: 0.0 for c in cands}, 0
            for back in a.auto_back:
                tp = round(tk - back, 3)
                if tp in rows:
                    for c in cands:
                        e = station_mean_err(rows[tp]["fcs"][c][:-1], rows[tp]["truth"][:-1], int(round(back / 30.0)))
                        score[c] += 0.0 if np.isnan(e) else e
                    used += 1
            best = min(cands, key=lambda c: score[c]) if used else last
            last = best
            th = row["truth"][-1]
            hist = row["base"]["hist"]
            now_mean = float(hist[:, -1].mean())
            slope = float((hist[:, -1] - hist[:, -7]).mean() / 6.0)
            steps = np.arange(1, T_OUT + 1)
            preds = {"model auto": row["fcs"][best][-1],
                     "model 45 people": row["fcs"][fixed[0]][-1],
                     "model 20 people": row["fcs"][fixed[1]][-1],
                     "model 0 people": row["fcs"][fixed[2]][-1],
                     "others (now)": np.full(T_OUT, now_mean),
                     "others + trend": now_mean + slope * steps,
                     "nearest (now)": np.full(T_OUT, float(hist[near, -1])),
                     "own (reference)": np.full(T_OUT, row["own"]) if not np.isnan(row["own"]) else np.full(T_OUT, np.nan)}
            for n in NAMES:
                out[n].append(mae(preds[n], th) if n != "own (reference)" or not np.isnan(row["own"]) else np.nan)
            who.append(h.id)
        print(f"hidden station {h.id}: {len(rows)} forecast times", flush=True)

    out = {n: np.array(v) for n, v in out.items()}
    d = {"station": np.array(who), **out}
    summary_tmp = os.path.join(os.path.dirname(os.path.abspath(a.save)) if a.save else ".", "_loso_tmp.npz")
    np.savez(summary_tmp, station=d["station"], **{"err_" + n.replace(" ", "_"): d[n] for n in NAMES})
    summary([summary_tmp])
    if a.save:
        os.replace(summary_tmp, a.save)
        print("saved", a.save)
    else:
        os.remove(summary_tmp)


if __name__ == "__main__":
    main()
