"""
Forecast error (RMSE, MAE) and confusion matrix of the warning on real days.
Input: the day files of real_check.py --save-rows (the same files real_warn.py reads). No new forecasts are made.

Part 1, error of the forecast of the mean CO2 of the wall stations, for the next 6 steps of 30 s (3 minutes):
  persistence   says that the CO2 stays as it is now
  trend         continues the slope of the last 3 minutes
  model         the sensor model
  average       the average of trend and model
  error e = forecast - measured mean at the same moment (ppm). RMSE = sqrt(mean(e^2)), MAE = mean(|e|).
  Shown for all 6 steps together and for the last step (3 minutes ahead).

Part 2, confusion matrix of the warning (margin 0, the rule of real_warn.py with --fixed-margin 0), for each limit L.
  Every forecast time at which the mean of the stations is below L counts once.
  warning     the forecast of the rule reaches L within the next 3 minutes
  limit hit   the measured mean reaches L within the next 3 minutes
  TP = warning and limit hit, FN = no warning but limit hit, FP = warning but no limit hit, TN = neither.
  precision = TP / (TP + FP), recall = TP / (TP + FN), false-alarm rate = FP / (FP + TN).
  These are counts of forecast times (every 30 s), not of events. The events of the warning test (real_warn.py) join forecast
  times that follow each other.

Usage: python real_metrics.py day1.npz day2.npz ... [--limits 700 800 1000]
"""
import argparse
import warnings

import numpy as np

import real_warn as rw


def errors(files):
    rows = {"persistence": [], "trend": [], "model": [], "average": []}
    truth = []
    for f in files:
        z = np.load(f)
        if "tm" not in z.files:
            raise SystemExit(f"{f}: old file without tm/fm/trm. Make it again with real_check.py --save-rows.")
        o = np.argsort(z["t"])
        pm, tm, fm, trm = (z[k][o] for k in ("pm", "tm", "fm", "trm"))
        rows["persistence"].append(np.repeat(pm[:, None], tm.shape[1], 1))
        rows["trend"].append(trm)
        rows["model"].append(fm)
        rows["average"].append((fm + trm) / 2.0)
        truth.append(tm)
    truth = np.concatenate(truth)
    return {k: np.concatenate(v) for k, v in rows.items()}, truth


def part1(files):
    fc, tm = errors(files)
    ok = ~np.isnan(tm)
    print("Part 1: forecast error of the mean CO2 of the wall stations [ppm]")
    print(f"  {'rule':12s} {'RMSE all':>9s} {'MAE all':>8s} {'RMSE 3 min':>11s} {'MAE 3 min':>10s}")
    for name, f in fc.items():
        e = f - tm
        all_e = e[ok]
        last = e[:, -1][ok[:, -1]]
        print(f"  {name:12s} {np.sqrt(np.mean(all_e ** 2)):9.2f} {np.mean(np.abs(all_e)):8.2f} "
              f"{np.sqrt(np.mean(last ** 2)):11.2f} {np.mean(np.abs(last)):10.2f}")
    print(f"  samples: {int(ok.sum())} values at all 6 steps, {int(ok[:, -1].sum())} at the last step (3 minutes)")


def part2(files, limits):
    days = [rw.load(f) for f in files]
    print("\nPart 2: confusion matrix of the warning, margin 0 (counts of forecast times)")
    print(f"  {'limit':>9s} {'rule':8s} {'TP':>6s} {'FN':>6s} {'FP':>6s} {'TN':>7s} {'precision':>10s} {'recall':>7s} {'false-alarm rate':>17s}")
    for lim in limits:
        for name, key in (("trend", "s_trend"), ("model", "s_model"), ("average", "s_avg")):
            tp = fn = fp = tn = 0
            for d in days:
                use = d["valid"] & (d["now"] < lim)
                warn = d[key] >= lim
                hit = d["real_max"] >= lim
                tp += int((use & warn & hit).sum())
                fn += int((use & ~warn & hit).sum())
                fp += int((use & warn & ~hit).sum())
                tn += int((use & ~warn & ~hit).sum())
            prec = tp / (tp + fp) if tp + fp else float("nan")
            rec = tp / (tp + fn) if tp + fn else float("nan")
            far = fp / (fp + tn) if fp + tn else float("nan")
            print(f"  {lim:6g} ppm {name:8s} {tp:6d} {fn:6d} {fp:6d} {tn:7d} {prec:10.2f} {rec:7.2f} {far:17.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--limits", type=float, nargs="+", default=list(rw.LIMITS))
    a = ap.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        part1(a.files)
        part2(a.files, a.limits)


if __name__ == "__main__":
    main()
