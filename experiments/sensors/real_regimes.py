"""
When does the model help on REAL days, and when not? Reads the .npz files of real_check.py --save-rows (any run folder,
for example ~/real_layout/correct_auto_st_real6/2026-12-04.npz). Nothing is run, nothing is trained.

For every forecast time the station-mean forecast of the model (fo), the persistence (po, the mean now), the trend rule (tro)
and the measured station mean (tto) are in the file. The times are sorted by the REAL change of the station mean
(measured mean at the last forecast step minus the mean now):
  falling  (CO2 goes down: windows open, people left),  flat,  rising (people there, room closed)
and for each group the mean absolute error [ppm] of model, persistence and trend is printed.
Below: does the model forecast the CHANGE? For the forecast change (model minus now) and the real change,
  slope   regression slope through zero (1 = right size, 0 = the model forecasts no change)
  corr    correlation between forecast change and real change
  sign    share of the times with a real change of at least 10 ppm where the model has the right sign
The same three numbers are printed for the trend rule. A model that only continues the trend has the same numbers as the trend.

  python real_regimes.py ~/real_layout/correct_auto_st_real6/20??-??-??.npz
"""
import argparse

import numpy as np

EDGES = (-1e9, -15.0, -5.0, 5.0, 15.0, 1e9)
LABELS = ("falling > 15", "falling 5-15", "flat (+-5)", "rising 5-15", "rising > 15")


def load(files):
    rows = []
    for f in files:
        z = np.load(f)
        for fo, po, tro, tto in zip(z["fo"], z["po"], z["tro"], z["tto"]):
            ok = ~np.isnan(tto)
            if ok.sum() < 1:
                continue
            last = int(np.where(ok)[0].max())
            now = po[ok][0]
            rows.append({"err_model": np.mean(np.abs(fo[ok] - tto[ok])), "err_pers": np.mean(np.abs(po[ok] - tto[ok])),
                         "err_trend": np.mean(np.abs(tro[ok] - tto[ok])),
                         "change": tto[last] - now, "d_model": fo[last] - now, "d_trend": tro[last] - now})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    rows = load(a.files)
    print(f"{len(rows)} forecast times from {len(a.files)} files. Mean absolute error of the station mean [ppm].\n")
    ch = np.array([r["change"] for r in rows])
    print(f"{'real change':>14s} {'times':>6s} {'model':>8s} {'persistence':>12s} {'trend':>8s}")
    for lo, hi, lab in zip(EDGES[:-1], EDGES[1:], LABELS):
        sel = [r for r in rows if lo <= r["change"] < hi]
        if sel:
            print(f"{lab:>14s} {len(sel):6d} {np.mean([r['err_model'] for r in sel]):8.2f} "
                  f"{np.mean([r['err_pers'] for r in sel]):12.2f} {np.mean([r['err_trend'] for r in sel]):8.2f}")
    print(f"{'all':>14s} {len(rows):6d} {np.mean([r['err_model'] for r in rows]):8.2f} "
          f"{np.mean([r['err_pers'] for r in rows]):12.2f} {np.mean([r['err_trend'] for r in rows]):8.2f}")

    print("\nDoes the forecast get the CHANGE of the station mean right?")
    print(f"{'':>10s} {'slope':>7s} {'corr':>7s} {'sign (|change| >= 10 ppm)':>27s}")
    big = np.abs(ch) >= 10.0
    for name, key in (("model", "d_model"), ("trend", "d_trend")):
        d = np.array([r[key] for r in rows])
        slope = float((d * ch).sum() / max((ch * ch).sum(), 1e-9))
        corr = float(np.corrcoef(d, ch)[0, 1]) if d.std() > 0 and ch.std() > 0 else float("nan")
        sign = float(np.mean(np.sign(d[big]) == np.sign(ch[big]))) if big.any() else float("nan")
        print(f"{name:>10s} {slope:7.2f} {corr:7.2f} {100 * sign:24.0f} % (of {int(big.sum())} times)")
    dm = np.array([r["d_model"] for r in rows])
    dt = np.array([r["d_trend"] for r in rows])
    if dm.std() > 0 and dt.std() > 0:
        print(f"\ncorrelation between the model's forecast change and the trend's: {np.corrcoef(dm, dt)[0, 1]:.2f}"
              f"  (1 = the model only continues the trend)")


if __name__ == "__main__":
    main()
