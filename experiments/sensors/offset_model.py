"""
Is a SIMPLE model as good as the GNOT at the one thing that matters for the seating area: the offset between the seating-area mean
and the mean of the wall stations? Nothing is trained with GPU, this runs on the CPU in a minute or two.

In the simulation the seating area is about 61 ppm above the wall stations; the GNOT estimates this offset with an error of about
23 ppm (true people) and 32 ppm (40 people). Here the offset is predicted from what the sensors and the room settings give:
the 8 window speeds, the 2 door states, the people, the six station values now (their level and how they differ), their trend and
the physics numbers of sensor_model.physics_features. The same samples as in diagnose_sensor / sim_baselines are used (people drawn from 10 to 80).

Methods (mean absolute error of the offset over the forecast steps, ppm; the offset is predicted as one number per sample):
  constant         the mean offset of the training scenarios
  ratio            offset = k * station mean now (k fitted)
  ridge            linear model on the features above
  boosting         gradient boosting on the same features (only if scikit-learn is installed)
Each is run with the true people, with the people set to 40 at the test (as on the real days) and without a people number.
The error is measured with whole scenarios held out (cross-validation over the scenarios, so a scenario is never in both parts), and
on the fixed split of the scenario file (train scenarios -> test scenarios), which is the test of the GNOT.
Also the seating-area mean error of "station mean now + predicted offset" is printed.

  python offset_model.py --data-dir <data_transitions_v4> --scenarios <scenarios_v4.txt>      (with SENSOR_NO_DOORS=1)
"""
import argparse

import numpy as np
import torch

import stations as st
from sensor_model import SensorPlaneData, physics_features
import common
from forecast import T_OUT
from train_forecast import split

try:
    from sklearn.ensemble import GradientBoostingRegressor
except ImportError:
    GradientBoostingRegressor = None


def features(hist, V, n, people):
    """hist: (stations, steps) CO2 above outdoor air. V: (10,) windows and doors. n: people. Returns the feature vector."""
    now = hist[:, -1]
    mean = float(now.mean())
    slope = float((now - hist[:, -7]).mean() / 6.0)
    phys = physics_features(torch.tensor(V, dtype=torch.float32)[None], torch.tensor([[n]], dtype=torch.float32))[0].numpy()
    parts = [np.array([mean, slope]), now - mean, V, phys]
    if people:
        parts.append(np.array([n]))
    else:
        parts[-1] = np.delete(phys, 2)           # the equilibrium level (index 2) uses the people
    return np.concatenate(parts)


def build(files, dev, every, seed):
    data = SensorPlaneData(files, dev, transitions=True, stations=st.STATIONS)
    (x0, x1), (y0, y1), _ = common.SEAT_BOX
    xy = data.xyz[:, :2]
    seat = ((xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)).cpu().numpy()
    idx = data.hist_idx.cpu().numpy()
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(len(data.cases)):
        V = data.V[k].cpu().numpy()
        for t0 in data.t0s[k][::every]:
            n, na = (float(x) for x in rng.uniform(10.0, 80.0, 2))
            hist, fut = data.sample(k, t0, n, na)
            hist, fut = hist.cpu().numpy(), fut.cpu().numpy()
            if np.linalg.norm(fut) == 0:
                continue
            hh = hist[idx]
            off = fut[seat].mean(0) - fut[idx].mean(0)                    # (T_OUT,) true offset per step
            rows.append({"group": k, "V": V, "n": n, "hist": hh, "off": off, "now": float(hh[:, -1].mean()),
                         "seat": fut[seat].mean(0)})
    return rows


def matrix(rows, people_mode):
    """people_mode: 'true' (true n), 'fixed' (n = 40 in the features), 'none' (no people number)."""
    X = []
    for r in rows:
        n = 40.0 if people_mode == "fixed" else r["n"]
        X.append(features(r["hist"], r["V"], n, people_mode != "none"))
    return np.array(X)


def fit_predict(method, Xtr, ytr, ltr, Xte, lte):
    """ytr: offset per training sample (mean over the steps). ltr / lte: station mean now. Returns the predicted offsets for the test."""
    if method == "constant":
        return np.full(len(Xte), ytr.mean())
    if method == "ratio":
        k = float((ltr * ytr).sum() / max((ltr * ltr).sum(), 1e-9))
        return k * lte
    if method == "ridge":
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        A = (Xtr - mu) / sd
        w = np.linalg.solve(A.T @ A + 1.0 * len(A) * 0.01 * np.eye(A.shape[1]), A.T @ (ytr - ytr.mean()))
        return ytr.mean() + ((Xte - mu) / sd) @ w
    if method == "boosting":
        m = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)
        return m.fit(Xtr, ytr).predict(Xte)
    raise ValueError(method)


def scores(rows_te, pred):
    off_err = np.mean([np.abs(p - r["off"]).mean() for r, p in zip(rows_te, pred)])
    seat_err = np.mean([np.abs(r["now"] + p - r["seat"]).mean() for r, p in zip(rows_te, pred)])
    return float(off_err), float(seat_err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--folds", type=int, default=8)
    ap.add_argument("--curve", action="store_true",
                    help="also the learning curve: error of the offset on the test scenarios against the number of training scenarios")
    a = ap.parse_args()
    dev = torch.device("cpu")
    tr_files, te_files = split(a.data_dir, a.scenarios, with_s00=False)
    files = tr_files + te_files
    rows = build(files, dev, a.every, 1234)
    is_test = np.array([r["group"] >= len(tr_files) for r in rows])
    groups = np.array([r["group"] for r in rows])
    y = np.array([r["off"].mean() for r in rows])
    level = np.array([r["now"] for r in rows])
    print(f"{len(files)} scenarios ({len(tr_files)} train, {len(te_files)} test), {len(rows)} samples. "
          f"Mean offset seating area minus station mean: {y.mean():+.1f} ppm (sd {y.std():.1f})")
    methods = ["constant", "ratio", "ridge"] + (["boosting"] if GradientBoostingRegressor is not None else [])
    if GradientBoostingRegressor is None:
        print("(scikit-learn is not installed: no boosting)")
    print("\nerror of the OFFSET [ppm] and of the SEATING-AREA mean = station mean now + offset [ppm]")
    print("(for comparison, the GNOT on the 16 test scenarios, measured: offset 23.34 / 31.84, seating area 23.44 / 32.33 "
          "with true people / 40 people)")
    print(f"\n{'method':>10s} {'people':>7s} | {'scenarios held out':^21s} | {'train -> test split':^21s}")
    print(f"{'':>10s} {'':>7s} | {'offset':>10s} {'seating':>10s} | {'offset':>10s} {'seating':>10s}")
    for method in methods:
        for mode in ("true", "fixed", "none"):
            if method in ("constant", "ratio") and mode != "true":
                continue
            Xtrain = matrix(rows, "true" if mode == "fixed" else mode)          # trained with the true people
            Xtest = matrix(rows, mode)
            pred = np.zeros(len(rows))
            for f in range(a.folds):                                            # whole scenarios held out
                te = (groups % a.folds) == f
                if not te.any():
                    continue
                pred[te] = fit_predict(method, Xtrain[~te], y[~te], level[~te], Xtest[te], level[te])
            cv = scores(rows, pred)
            tr = ~is_test
            p2 = fit_predict(method, Xtrain[tr], y[tr], level[tr], Xtest[is_test], level[is_test])
            sp = scores([r for r, t in zip(rows, is_test) if t], p2)
            label = {"true": "true", "fixed": "40", "none": "none"}[mode] if method not in ("constant", "ratio") else "-"
            print(f"{method:>10s} {label:>7s} | {cv[0]:10.2f} {cv[1]:10.2f} | {sp[0]:10.2f} {sp[1]:10.2f}")

    if a.curve:
        print("\nlearning curve: error of the OFFSET [ppm] on the 16 test scenarios, trained with n randomly chosen training scenarios "
              "(5 random choices each: mean, and lowest to highest)")
        print(f"{'n':>4s} " + " ".join(f"{m_ + ' ' + md:>26s}" for m_ in methods[2:] for md in ("true", "none")))
        rng = np.random.default_rng(0)
        Xs = {md: matrix(rows, md) for md in ("true", "none")}
        for n_tr in (6, 13, 26, 39, 52):
            n_tr = min(n_tr, len(tr_files))
            res = {(m_, md): [] for m_ in methods[2:] for md in ("true", "none")}
            for _ in range(5):
                keep = rng.choice(len(tr_files), n_tr, replace=False)
                tr = np.isin(groups, keep)
                for m_ in methods[2:]:
                    for md in ("true", "none"):
                        p2 = fit_predict(m_, Xs[md][tr], y[tr], level[tr], Xs[md][is_test], level[is_test])
                        res[(m_, md)].append(scores([r for r, t in zip(rows, is_test) if t], p2)[0])
            print(f"{n_tr:4d} " + " ".join(f"{np.mean(v):9.2f} ({min(v):5.1f} - {max(v):5.1f})" for v in res.values()))


if __name__ == "__main__":
    main()
