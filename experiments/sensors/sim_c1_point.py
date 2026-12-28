"""
What should Station-C1 read in the SIMULATION, compared with the wall stations? Nothing is trained, no model is used: only the
simulated CO2 maps (all scenarios of the transition data). For every sample (scenario, time, people now and before, drawn like in
sim_baselines.py) the difference is taken at the same moment

    C1 point minus the mean of the six wall stations (W2..W7)

with the real heights (C1 at 2.10 m, wall stations at 2.80 m) if the simulation has planes at these heights (the nearest plane is
used, and printed), and also with all at the model plane (1.6 m). The seating-area mean (SEAT_BOX) is given for comparison.
The real value (first 50 min of 8 Dec 2026, C1 not yet calibrated): about -44 ppm. The result is printed for all samples, for
three groups of people now, and for the late times of the transitions (t0 >= 30, 15 min after the window change, closer to a steady room).

  python sim_c1_point.py --data-dir <data_transitions_v4> --scenarios <scenarios_v4.txt> [--every 4]
(with SENSOR_NO_DOORS=1; --files a.npz b.npz ... instead of --data-dir/--scenarios for single files)
"""
import argparse

import numpy as np

import stations as st
from sensor_model import SensorPlaneData
import common
from train_forecast import split

C1 = (4.7935, 4.5711)
Z_C1, Z_WALL = 2.10, 2.80


def percentile_line(v):
    p = np.percentile(v, [10, 50, 90])
    return f"mean {v.mean():7.1f}  median {p[1]:7.1f}  10-90 % range {p[0]:7.1f} to {p[2]:7.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir")
    ap.add_argument("--scenarios")
    ap.add_argument("--files", nargs="+")
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.files:
        files = a.files
    else:
        tr, te = split(a.data_dir, a.scenarios, with_s00=False)
        files = list(tr) + list(te)
    dev = "cpu"
    # planes at the model height and at the real heights
    d16 = SensorPlaneData(files, dev, z=1.6, transitions=True)
    dc = SensorPlaneData(files, dev, z=Z_C1, transitions=True)
    dw = SensorPlaneData(files, dev, z=Z_WALL, transitions=True)
    print(f"{len(files)} scenarios. Planes used: model {d16.xyz[0, 2]:.2f} m, C1 {dc.xyz[0, 2]:.2f} m (real 2.10), wall stations {dw.xyz[0, 2]:.2f} m (real 2.80)")

    def cell(d, x, y):
        xy = d.xyz[:, :2]
        return int(((xy[:, 0] - x) ** 2 + (xy[:, 1] - y) ** 2).argmin())

    wall16 = d16.hist_idx                              # nearest cells of the six wall stations
    wallw = dw.hist_idx
    c16, cc = cell(d16, *C1), cell(dc, *C1)
    mid16, rear16 = cell(d16, 7.75, 4.5), cell(d16, 11.5, 4.5)
    (x0, x1), (y0, y1), _ = common.SEAT_BOX
    xy = d16.xyz[:, :2]
    seat = ((xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)).nonzero().flatten()
    print(f"C1 point cell at ({d16.xyz[c16, 0]:.2f}, {d16.xyz[c16, 1]:.2f}); wall stations {len(wall16)}; seating-area cells {len(seat)}")
    rng = np.random.default_rng(a.seed)
    rows = []
    for k in range(len(d16.cases)):
        for t0 in d16.t0s[k][::a.every]:
            n, na = (float(x) for x in rng.uniform(10.0, 80.0, 2))
            h16, _ = d16.sample(k, t0, n, na)
            hc, _ = dc.sample(k, t0, n, na)
            hw, _ = dw.sample(k, t0, n, na)
            wm16 = float(h16[wall16, -1].mean())
            wmw = float(hw[wallw, -1].mean())
            rows.append({"n": n, "t0": t0, "c1_16": float(h16[c16, -1]) - wm16, "c1_real": float(hc[cc, -1]) - wmw,
                         "mid": float(h16[mid16, -1]) - wm16, "rear": float(h16[rear16, -1]) - wm16,
                         "seat": float(h16[seat, -1].mean()) - wm16, "wm": wm16})
    arr = {key: np.array([r[key] for r in rows]) for key in rows[0]}
    groups = [("all samples", np.ones(len(rows), bool)), ("people now 10-30", arr["n"] < 30),
              ("people now 30-55", (arr["n"] >= 30) & (arr["n"] < 55)), ("people now 55-80", arr["n"] >= 55),
              ("late times (t0 >= 30)", arr["t0"] >= 30)]
    labels = (("c1_real", "C1 (2.10 m) minus wall mean (2.80 m)  [real heights]"),
              ("c1_16", "C1 minus wall mean, all at 1.6 m"),
              ("mid", "middle of the seats (7.75, 4.5) minus wall mean, 1.6 m"),
              ("rear", "rear of the seats (11.5, 4.5) minus wall mean, 1.6 m"),
              ("seat", "seating-area mean minus wall mean, 1.6 m"))
    print(f"\n{len(rows)} samples. Difference of the CO2 at the same moment [ppm] (positive = above the wall mean)")
    for gname, m in groups:
        if m.sum() == 0:
            continue
        print(f"\n{gname} ({int(m.sum())} samples), wall mean excess over outdoor {arr['wm'][m].mean():.0f} ppm")
        for key, lab in labels:
            print(f"   {lab:62s} {percentile_line(arr[key][m])}")
    print("\nReal C1 minus wall mean, first 50 min of 8 Dec 2026 (C1 not calibrated): about -44 ppm (range -21 to -73).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
