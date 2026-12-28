"""
Station-C1 (id 9, in the seating area) against the six wall stations, on the real export of the dashboard. Runs on a PC, reads only the file.

  python c1_check.py <export csv> [--c1 9] [--night 02:00 05:00] [--day 06:00 18:00]

Times in the export are UTC. Steps:
1. Every station is put on a 2 min grid (mean of the values in the bin). The wall mean is the mean over the wall stations 1-6 that
   have a value in the bin (at least 4).
2. The CO2 sensors differ by an offset of tens of ppm. For every date the quiet hours (default 02:00-05:00 UTC, empty room) give the
   offset of C1: median of (C1 minus wall mean) over these hours. C1 is calibrated with it, the wall mean is left as it is.
   The date's day hours (default 06:00-18:00 UTC) are then scored. A date without quiet-hour data of C1 is shown with the raw difference only.
3. Printed per date: the offset, then per hour the wall mean, calibrated C1, difference C1 minus wall mean, and how far apart the wall
   stations are (highest minus lowest). At the end the difference is summed up over all day hours, split by the level of the wall mean.
The simulation (sim_c1_point.py, 68 scenarios, all at 1.58 m): C1 point minus wall mean has the mean +16.7, median +8.2 and 10-90 % range
-56.8 to +89.9 ppm; by people: 10-30 +6.1, 30-55 +17.1, 55-80 +23.5. The simulated samples have a wall-mean level of 88 ppm above outdoor
on average (126 with 55-80 people). Middle of the seats (7.75, 4.5) +85.1, rear (11.5, 4.5) +110.7, seating-area mean +61.2.
First 50 min of 8 Dec 2026 (C1 not calibrated): about -44 ppm.
"""
import argparse

import numpy as np
import pandas as pd

OUTDOOR = 400.0
SIM_TEXT = "simulation: C1 point minus wall mean mean +16.7, median +8.2, 10-90 % range -56.8 to +89.9 ppm"


def hm(text):
    h, m = text.split(":")
    return int(h) * 60 + int(m)


def grid(df, sid):
    s = df[df.station_id == sid].set_index("time").scd41_co2_ppm.resample("2min").mean()
    return s


def minute_of_day(index):
    return index.hour * 60 + index.minute


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--c1", type=int, default=9)
    ap.add_argument("--night", nargs=2, default=["02:00", "05:00"])
    ap.add_argument("--day", nargs=2, default=["06:00", "18:00"])
    ap.add_argument("--min-wall", type=int, default=4, help="at least this many wall stations with a value in a bin")
    a = ap.parse_args()
    df = pd.read_csv(a.csv, parse_dates=["time"])
    df = df.dropna(subset=["scd41_co2_ppm"])
    walls = sorted(s for s in df.station_id.unique() if s != a.c1 and s <= 6)
    if a.c1 not in set(df.station_id):
        print(f"no station {a.c1} in the file")
        return 1
    c1 = grid(df, a.c1)
    wall = pd.concat([grid(df, s) for s in walls], axis=1, sort=True)
    wm = wall.mean(axis=1)
    wm[wall.notna().sum(axis=1) < a.min_wall] = np.nan
    spread = wall.max(axis=1) - wall.min(axis=1)
    t = pd.concat([wm.rename("wm"), c1.rename("c1"), spread.rename("spread")], axis=1, sort=True).dropna(subset=["wm", "c1"])
    t["diff_raw"] = t.c1 - t.wm
    t["date"] = t.index.date
    t["mins"] = minute_of_day(t.index)
    n0, n1 = hm(a.night[0]), hm(a.night[1])
    d0, d1 = hm(a.day[0]), hm(a.day[1])
    print(f"C1 = station {a.c1}, wall stations {walls}. {len(t)} bins of 2 min with C1 and at least {a.min_wall} wall stations, "
          f"from {t.index.min()} to {t.index.max()} UTC")
    print(f"Quiet hours {a.night[0]}-{a.night[1]} UTC give the offset of C1; day hours {a.day[0]}-{a.day[1]} UTC are scored.\n")
    scored = []
    for date, g in t.groupby("date"):
        night = g[(g.mins >= n0) & (g.mins < n1)]
        day = g[(g.mins >= d0) & (g.mins < d1)]
        if len(night) >= 10:
            off = float(night.diff_raw.median())
            qwm = float(night.wm.mean())
            print(f"{date}: offset of C1 from the quiet hours {off:+.1f} ppm ({len(night)} bins, wall mean {qwm:.0f} ppm"
                  f"{'' if qwm < OUTDOOR + 120 else ', not really quiet!'}), {len(day)} day bins")
            cal = True
        else:
            off = 0.0
            cal = False
            print(f"{date}: no quiet-hour data of C1 ({len(night)} bins), raw difference only, {len(day)} day bins")
        if len(day) == 0:
            continue
        day = day.copy()
        day["diff"] = day.diff_raw - off
        day["cal"] = cal
        scored.append(day)
        print(f"   hour UTC   wall mean   C1 (calibrated)   C1 minus wall mean   wall stations spread   bins")
        for h, gh in day.groupby(day.index.hour):
            print(f"   {h:02d}:00      {gh.wm.mean():8.0f}   {(gh.c1 - off).mean():15.0f}   {gh['diff'].mean():18.1f}   "
                  f"{gh.spread.mean():20.0f}   {len(gh):4d}")
    if not scored:
        print("\nno day hours to score")
        return 0
    s = pd.concat(scored)
    for title, m in (("all days with calibrated C1", s.cal), ("days without calibration (raw)", ~s.cal)):
        x = s[m]
        if len(x) == 0:
            continue
        print(f"\n{title}: {len(x)} bins")
        groups = [("all", np.ones(len(x), bool)), ("wall mean below 500 ppm (empty or nearly)", x.wm < 500),
                  ("wall mean 500-700 ppm", (x.wm >= 500) & (x.wm < 700)), ("wall mean 700-900 ppm", (x.wm >= 700) & (x.wm < 900)),
                  ("wall mean above 900 ppm", x.wm >= 900)]
        for name, mm in groups:
            v = x[mm]["diff"]
            if len(v) < 5:
                continue
            p = np.percentile(v, [10, 50, 90])
            print(f"   {name:42s} {len(v):5d} bins   mean {v.mean():7.1f}   median {p[1]:7.1f}   10-90 % range {p[0]:7.1f} to {p[2]:7.1f}")
    print(f"\nFor comparison, {SIM_TEXT}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
