"""
Does the sensor model beat simple rules in the SIMULATION, with the same test as on real data?
Only reads the trained members, nothing is trained. The test scenarios of the scenario file are used (not seen in training).

For every test sample the model gets the newest station histories (6 min) and forecasts the next T_OUT steps (30 s each).
Three questions, always against rules that need no model (all errors are mean absolute errors in ppm over the forecast steps):

1. station mean      mean over the stations. Model against: stays (now) and trend (slope of the last 3 min).
2. hidden station    one station is hidden, the model gets the other stations. Model against: others stay, others + trend,
                     nearest station stays, own (the hidden station itself stays, only a reference, not possible without it).
3. seating area      mean over the seating area (SEAT_BOX of common.py). Model against: station mean stays, station mean
                     + trend. Also "true seat map stays" (needs the true map, only a reference).

The model is run with the true people number and with a fixed 40 (as on the real days, where the people are not known).
Then the same errors are split by the size of the real change of the station mean over the forecast steps,
and a sensitivity test shows how much the forecast changes when windows, people and doors are changed
(the window speeds go to zero or double, the people go to half or double, the doors are switched).

  python sim_baselines.py --data-dir <data_transitions_v4> --scenarios <scenarios_v4.txt> --tag st_real6 --transitions
(with SENSOR_NO_DOORS=1 for the 6-station models.) --every n uses every n-th time of each scenario.
"""
import argparse
import os

import numpy as np
import torch

import stations as st
from sensor_model import SensorPlaneData      # also puts the folder of the simulations on the path
import common
from diagnose_sensor import load_members
from forecast import T_OUT
from train_forecast import split

SAMPLES = ("model", "model 40 people", "stays (now)", "trend")


def fc(models, qxyz, hx, hh, V, N, hist_len):
    """Ensemble mean forecast at the query points (M, T_OUT)."""
    q_hist = torch.zeros(1, qxyz.shape[0], hist_len, device=qxyz.device)
    outs = [m(qxyz.unsqueeze(0), q_hist, hx.unsqueeze(0), hh.unsqueeze(0), V.unsqueeze(0), N)[0][0] for m in models]
    return torch.stack(outs).mean(0)


def trend(hist_stations, steps):
    """Mean of the stations now + slope of the last 3 min (6 steps) times the forecast step."""
    now = hist_stations[:, -1].mean()
    slope = (hist_stations[:, -1] - hist_stations[:, -7]).mean() / 6.0
    return now + slope * steps


def run(models, data, hist_len, every, seed, kinds, limits=(700.0, 800.0)):
    dev = data.dev
    (x0, x1), (y0, y1), _ = common.SEAT_BOX
    xy = data.xyz[:, :2]
    seat = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
    steps = torch.arange(1, T_OUT + 1, device=dev, dtype=torch.float32)
    idx_all = data.hist_idx
    wall = [i for i, kd in enumerate(kinds) if kd != "virtual"]      # the real (wall) stations
    virt = [i for i, kd in enumerate(kinds) if kd == "virtual"]      # what-if stations in the seating area (if any)
    idx = idx_all[wall]
    rng = np.random.default_rng(seed)
    mae = lambda a, b: float((a - b).abs().mean())
    rows = []                                   # one dict per sample
    n_st = len(wall)
    out = st.CO2_OUTDOOR
    for k in range(len(data.cases)):
        n_inlet = int((data.V[k][:8] > 0).sum())
        for t0 in data.t0s[k][::every]:
            if data.H is not None:
                n, na = (float(x) for x in rng.uniform(10.0, 80.0, 2))
            else:
                n, na = data.N_ref[k], 0.0
            hist, fut = data.sample(k, t0, n, na)
            if torch.linalg.norm(fut) == 0:
                continue
            hha, hxa, V = hist[idx_all], data.xyz[idx_all], data.V[k]          # all stations the model gets
            hh = hha[wall]                                                    # the wall stations
            Nt = torch.tensor([[n]], device=dev)
            full = fc(models, data.xyz, hxa, hha, V, Nt, hist_len)
            full40 = fc(models, data.xyz, hxa, hha, V, torch.tensor([[40.0]], device=dev), hist_len)
            tru_sm = fut[idx].mean(0)
            tru_seat = fut[seat].mean(0)
            tm = trend(hh, steps)
            now = hh[:, -1].mean()
            r = {"inlets": n_inlet, "change": float((tru_sm - now).abs().max()),
                 "sm_model": mae(full[idx].mean(0), tru_sm), "sm_model40": mae(full40[idx].mean(0), tru_sm),
                 "sm_stays": mae(now.expand_as(tru_sm), tru_sm), "sm_trend": mae(tm, tru_sm),
                 "seat_model": mae(full[seat].mean(0), tru_seat), "seat_model40": mae(full40[seat].mean(0), tru_seat),
                 "seat_stays": mae(hha[:, -1].mean().expand_as(tru_seat), tru_seat), "seat_trend": mae(trend(hha, steps), tru_seat),
                 "seat_truemap": mae(hist[seat, -1].mean().expand_as(tru_seat), tru_seat),
                 "seat_bias": float((tru_seat - tru_sm).mean())}
            if virt:       # the natural rule with a sensor in the seating area: its value stays / its trend
                r["seat_virt_stays"] = mae(hha[virt, -1].mean().expand_as(tru_seat), tru_seat)
                r["seat_virt_trend"] = mae(trend(hha[virt], steps), tru_seat)
            # warning on the seating-area mean (absolute CO2): real = it reaches the limit within the forecast; counted per sample
            preds = {"model": full[seat].mean(0).max() + out, "model 40 people": full40[seat].mean(0).max() + out,
                     "wall mean stays": hh[:, -1].mean() + out, "all stations stay": hha[:, -1].mean() + out}
            if virt:
                preds["sensor in the seats stays"] = hha[virt, -1].mean() + out
                preds["sensor in the seats trend"] = trend(hha[virt], steps).max() + out
            r["warn"] = {(name, lim): bool(v >= lim) for name, v in preds.items() for lim in limits}
            r["real"] = {lim: bool(tru_seat.max() + out >= lim) for lim in limits}
            # hybrid: the stations give the level (stays or trend), the model only gives the offset seating area minus station mean
            off = full[seat].mean(0) - full[idx].mean(0)
            off40 = full40[seat].mean(0) - full40[idx].mean(0)
            r.update({"hyb_stays": mae(now + off, tru_seat), "hyb_trend": mae(tm + off, tru_seat),
                      "hyb_stays40": mae(now + off40, tru_seat), "hyb_trend40": mae(tm + off40, tru_seat),
                      "off_err": mae(off, tru_seat - tru_sm), "off_err40": mae(off40, tru_seat - tru_sm)})
            hid = {key: [] for key in ("model", "model40", "others", "others_trend", "nearest", "own")}
            for s in wall:                                  # hide one wall station, the others (and the seating sensors) stay
                keep = [i for i in range(len(idx_all)) if i != s]
                hk, hxk = hha[keep], hxa[keep]
                q = data.xyz[idx_all[s]].unsqueeze(0)
                truth = fut[idx_all[s]]
                near = int(torch.argmin(torch.stack([(hxa[i, :2] - hxa[s, :2]).pow(2).sum() for i in keep])))
                hid["model"].append(mae(fc(models, q, hxk, hk, V, Nt, hist_len)[0], truth))
                hid["model40"].append(mae(fc(models, q, hxk, hk, V, torch.tensor([[40.0]], device=dev), hist_len)[0], truth))
                hid["others"].append(mae(hk[:, -1].mean().expand_as(truth), truth))
                hid["others_trend"].append(mae(trend(hk, steps), truth))
                hid["nearest"].append(mae(hk[near, -1].expand_as(truth), truth))
                hid["own"].append(mae(hha[s, -1].expand_as(truth), truth))
            r.update({"hid_" + key: float(np.mean(v)) for key, v in hid.items()})
            rows.append(r)
    return rows


def sensitivity(models, data, hist_len, every, seed):
    """Change of the forecast (station mean and seating-area mean, mean absolute change in ppm) when one input is changed."""
    dev = data.dev
    (x0, x1), (y0, y1), _ = common.SEAT_BOX
    xy = data.xyz[:, :2]
    seat = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
    idx = data.hist_idx
    rng = np.random.default_rng(seed)
    names = ["windows speed 0", "windows speed x2", "people x0.5", "people x2", "doors switched", "history + 50 ppm"]
    acc = {n: ([], []) for n in names}
    moved = []
    for k in range(len(data.cases)):
        for t0 in data.t0s[k][::every]:
            if data.H is not None:
                n, na = (float(x) for x in rng.uniform(10.0, 80.0, 2))
            else:
                n, na = data.N_ref[k], 0.0
            hist, fut = data.sample(k, t0, n, na)
            if torch.linalg.norm(fut) == 0:
                continue
            hh, hx, V = hist[idx], data.xyz[idx], data.V[k]
            Nt = torch.tensor([[n]], device=dev)
            base = fc(models, data.xyz, hx, hh, V, Nt, hist_len)
            moved.append(float((fut[idx].mean(0) - hh[:, -1].mean()).abs().mean()))
            V0 = V.clone(); V0[:8] = 0.0
            V2 = V.clone(); V2[:8] = V2[:8] * 2.0
            Vd = V.clone(); Vd[8:10] = 1.0 - Vd[8:10]
            tests = {"windows speed 0": (hh, V0, Nt), "windows speed x2": (hh, V2, Nt),
                     "people x0.5": (hh, V, 0.5 * Nt), "people x2": (hh, V, 2.0 * Nt),
                     "doors switched": (hh, Vd, Nt), "history + 50 ppm": (hh + 50.0, V, Nt)}
            for name, (h2, V2_, N2) in tests.items():
                alt = fc(models, data.xyz, hx, h2, V2_, N2, hist_len)
                if name == "history + 50 ppm":      # the forecast should move with the history (50 ppm), minus the 50 ppm itself
                    alt = alt - 50.0
                acc[name][0].append(float((alt[idx].mean(0) - base[idx].mean(0)).abs().mean()))
                acc[name][1].append(float((alt[seat].mean(0) - base[seat].mean(0)).abs().mean()))
    return names, acc, float(np.mean(moved))


def m(rows, key, sel=None):
    v = [r[key] for r in rows if sel is None or sel(r)]
    return float(np.mean(v)) if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--transitions", action="store_true")
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--z", type=float, default=1.6)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-files", type=int, default=0, help="only the first n test scenarios (quick test)")
    a = ap.parse_args()
    dev = torch.device(a.device)

    models, ck = load_members(a.tag, dev)
    used = st.by_name(ck["stations"])
    hist_len = ck.get("hist", 12)
    print(f"{len(models)} members, stations {ck['stations']}, forecast {T_OUT} steps = {T_OUT * 0.5:g} min")
    _, test_files = split(a.data_dir, a.scenarios, with_s00=False)
    if a.max_files:
        test_files = test_files[:a.max_files]
    data = SensorPlaneData(test_files, dev, z=a.z, transitions=a.transitions, stations=used, hist_len=hist_len,
                           t0_min=ck.get("t0_min", 0))
    with torch.no_grad():
        rows = run(models, data, hist_len, a.every, 1234, [x.kind for x in used])
        names, acc, moved = sensitivity(models, data, hist_len, a.every * 3, 4321)
    print(f"\n{len(test_files)} test scenarios, {len(rows)} samples. Mean absolute error in ppm over the forecast steps.")

    print("\n1. station mean")
    print(f"   model (true people) {m(rows, 'sm_model'):7.2f}   model (40 people) {m(rows, 'sm_model40'):7.2f}"
          f"   stays {m(rows, 'sm_stays'):7.2f}   trend {m(rows, 'sm_trend'):7.2f}")
    print("\n2. hidden station (mean over the hidden stations)")
    print(f"   model (true people) {m(rows, 'hid_model'):7.2f}   model (40 people) {m(rows, 'hid_model40'):7.2f}"
          f"   others stay {m(rows, 'hid_others'):7.2f}   others + trend {m(rows, 'hid_others_trend'):7.2f}"
          f"   nearest stays {m(rows, 'hid_nearest'):7.2f}   own stays (reference) {m(rows, 'hid_own'):7.2f}")
    print("\n3. seating-area mean")
    print(f"   model (true people) {m(rows, 'seat_model'):7.2f}   model (40 people) {m(rows, 'seat_model40'):7.2f}"
          f"   station mean stays {m(rows, 'seat_stays'):7.2f}   station mean + trend {m(rows, 'seat_trend'):7.2f}"
          f"   true seat map stays (reference) {m(rows, 'seat_truemap'):7.2f}")
    if "seat_virt_stays" in rows[0]:
        print(f"   sensor in the seating area (what-if station, not in the real room): its value stays {m(rows, 'seat_virt_stays'):7.2f}"
              f"   its trend {m(rows, 'seat_virt_trend'):7.2f}")
    print("   hybrid (stations give the level, the model only the offset seating area minus station mean):")
    print(f"     level stays + model offset:  true people {m(rows, 'hyb_stays'):7.2f}   40 people {m(rows, 'hyb_stays40'):7.2f}")
    print(f"     level trend + model offset:  true people {m(rows, 'hyb_trend'):7.2f}   40 people {m(rows, 'hyb_trend40'):7.2f}")
    print(f"     error of the offset itself:  true people {m(rows, 'off_err'):7.2f}   40 people {m(rows, 'off_err40'):7.2f}")
    print(f"   mean difference seating area minus station mean in the truth: {m(rows, 'seat_bias'):+.1f} ppm "
          f"(a model that only sees the stations has to learn this from the windows and people)")

    lims = sorted({lim for r in rows for lim in r["real"]})
    pred_names = list(dict.fromkeys(n for n, _ in rows[0]["warn"].keys()))
    print("\nWarning for the seating-area mean (absolute CO2), counted per sample: a real case = the seating-area mean reaches the limit "
          "within the forecast.\nThe samples have 10 to 80 people, so many cases are far from the limit. Margin 0. Cells: found / false alarms.")
    print(f"   {'limit':>6s} {'real':>5s}   " + "   ".join(f"{n[:26]:>26s}" for n in pred_names))
    for lim in lims:
        real = sum(r["real"][lim] for r in rows)
        cells = []
        for n in pred_names:
            f = sum(1 for r in rows if r["real"][lim] and r["warn"][(n, lim)])
            fa = sum(1 for r in rows if (not r["real"][lim]) and r["warn"][(n, lim)])
            cells.append(f"{f} / {fa}")
        print(f"   {lim:6.0f} {real:5d}   " + "   ".join(f"{c:>26s}" for c in cells))

    print("\nStation-mean error by the size of the real change of the station mean within the forecast "
          "(largest change in ppm):")
    print(f"   {'change':>10s} {'samples':>8s} {'model':>8s} {'stays':>8s} {'trend':>8s}")
    for lo, hi in ((0, 5), (5, 15), (15, 40), (40, 1e9)):
        sel = lambda r, lo=lo, hi=hi: lo <= r["change"] < hi
        n = sum(1 for r in rows if sel(r))
        label = f"{lo}-{hi:g}" if hi < 1e8 else f">{lo}"
        print(f"   {label:>10s} {n:8d} {m(rows, 'sm_model', sel):8.2f} {m(rows, 'sm_stays', sel):8.2f} {m(rows, 'sm_trend', sel):8.2f}")
    print("\nStation-mean error by the number of inlet windows of the scenario:")
    print(f"   {'inlets':>10s} {'samples':>8s} {'model':>8s} {'stays':>8s} {'trend':>8s}")
    for ni in sorted({r["inlets"] for r in rows}):
        sel = lambda r, ni=ni: r["inlets"] == ni
        print(f"   {ni:10d} {sum(1 for r in rows if sel(r)):8d} {m(rows, 'sm_model', sel):8.2f} "
              f"{m(rows, 'sm_stays', sel):8.2f} {m(rows, 'sm_trend', sel):8.2f}")

    print(f"\nSensitivity: how much the forecast moves when one input is changed (mean absolute change in ppm). "
          f"For comparison, the station mean really moves {moved:.1f} ppm within the forecast.")
    print(f"   {'input changed':>20s} {'station mean':>13s} {'seating area':>13s}")
    for n in names:
        print(f"   {n:>20s} {np.mean(acc[n][0]):13.2f} {np.mean(acc[n][1]):13.2f}")
    print("   (history + 50 ppm: the forecast should rise by 50 ppm, so the number shows the reaction beyond that)")


if __name__ == "__main__":
    main()
