"""
Zoom picture of one rise on a real day: the three forecasts of the warning test next to each other (local time).
Input: one day file of real_check.py --save-rows (the same files real_warn.py reads). No new forecasts are made.

Top panel (like plot_real_day.py):
  black line      CO2 in the room (mean of the six wall stations, measured)
  brown line      trend forecast made 3 min earlier (the current mean continued with the slope of the last 3 min)
  blue line       model forecast made 3 min earlier
  teal line       model and trend mixed (the mean of the two forecasts)
  dotted line     the limit; red dashed line: the moment the measured mean reaches the limit
Bottom panel, one row per forecast: the forecast times at which the rule warns (its forecast for the next 3 min reaches the limit,
margin 0, only times at which the measured mean is below the limit). The first bar of a row before the red line is the warning.
The printout lists, for every row, the time of the first warning of the rise and how many seconds before the limit it came.

Usage: python plot_real_zoom.py day_2026-12-09.npz --limit 800 --from 10:00 --to 11:00 --out real_zoom_0912.png
"""
import argparse
import warnings
from datetime import datetime, timedelta, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

import real_warn as rw

try:
    from zoneinfo import ZoneInfo
    LOCAL = ZoneInfo("Europe/Berlin")
    LOCAL.utcoffset(datetime(2026, 12, 1))
except Exception:
    LOCAL = timezone(timedelta(hours=1))            # winter time, right for all days of this thesis

ROWS = (("trend", "s_trend", "tab:brown"), ("model", "s_model", "tab:blue"), ("average", "s_avg", "teal"))


def local(x):
    return datetime.fromtimestamp(float(x), timezone.utc).astimezone(LOCAL).replace(tzinfo=None)


def at(day, hhmm):
    return datetime.strptime(f"{day} {hhmm}", "%Y-%m-%d %H:%M")


def broken(ts, ys, gap=90.0):
    """NaN where the data has a gap of more than `gap` s (no line across missing data)"""
    cut = np.where(np.diff(ts) > gap)[0] + 1
    return np.insert(ts, cut, np.nan), np.insert(ys, cut, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", help="one day .npz file of real_check.py --save-rows")
    ap.add_argument("--limit", type=float, default=800.0)
    ap.add_argument("--from", dest="t_from", default="10:00", help="start, local time")
    ap.add_argument("--to", dest="t_to", default="11:00", help="end, local time")
    ap.add_argument("--out", default="real_zoom.png")
    ap.add_argument("--dpi", type=int, default=140)
    ap.add_argument("--diff", action="store_true",
                    help="add a middle panel with forecast minus measured CO2 [ppm] (the forecast made 3 min earlier minus the "
                         "measured mean at the moment the forecast was meant for)")
    a = ap.parse_args()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        z = np.load(a.file)
        if "tm" not in z.files:
            raise SystemExit(f"{a.file}: old file without tm/fm/trm. Make it again with real_check.py --save-rows.")
        o = np.argsort(z["t"])
        t, pm, fm, trm = (z[k][o] for k in ("t", "pm", "fm", "trm"))
        d = rw.load(a.file)
    h = fm.shape[1] * rw.FC_STEP
    day = local(t[0]).date()
    lo, hi = at(day, a.t_from), at(day, a.t_to)
    xs = np.array([local(v) for v in t])
    ok = d["valid"] & ~np.isnan(fm[:, -1]) & ~np.isnan(trm[:, -1])
    sel = ok & (xs >= lo - timedelta(seconds=h)) & (xs <= hi)
    if not sel.any():
        raise SystemExit("no data in this time window")
    ts, ys = t[sel], pm[sel]
    series = {"trend": trm[sel][:, -1], "model": fm[sel][:, -1], "average": (fm[sel][:, -1] + trm[sel][:, -1]) / 2.0}

    if a.diff:
        fig, (ax, dx, bx) = plt.subplots(3, 1, figsize=(9.5, 7.4), sharex=True,
                                         gridspec_kw={"height_ratios": [3.2, 1.9, 1.2]})
    else:
        fig, (ax, bx) = plt.subplots(2, 1, figsize=(9.5, 5.6), sharex=True, gridspec_kw={"height_ratios": [3.2, 1.2]})
        dx = None
    top = (ax, dx, bx) if dx is not None else (ax, bx)       # panels that get the red line(s)
    nat = np.datetime64("NaT")
    tm_, ym_ = broken(ts, ys)
    ax.plot([local(v) if v == v else nat for v in tm_], ym_, color="k", lw=1.8, label="CO2 in the room (measured)")
    names = {"trend": "trend forecast", "model": "model forecast", "average": "model and trend mixed"}
    for key, _, col in ROWS:
        _, fy = broken(ts, series[key])
        ax.plot([local(v + h) if v == v else nat for v in tm_], fy, color=col, lw=1.2, label=f"{names[key]}, made 3 min earlier")
    ax.axhline(a.limit, color="k", lw=1, ls=":")

    if dx is not None:
        # forecast minus measured: the measured mean is read at the moment the forecast was meant for (t + h), by a straight line
        # between the two neighbouring readings; no value where the neighbours are more than 90 s apart (a gap in the data)
        tt, pp = t[~np.isnan(pm)], pm[~np.isnan(pm)]
        aim = ts + h
        j = np.clip(np.searchsorted(tt, aim), 1, len(tt) - 1)
        near = (tt[j] - tt[j - 1]) <= 90.0
        meas = np.where(near & (aim >= tt[0]) & (aim <= tt[-1]), np.interp(aim, tt, pp), np.nan)
        for key, _, col in ROWS:
            err = series[key] - meas
            _, fy = broken(ts, err)
            dx.plot([local(v + h) if v == v else nat for v in tm_], fy, color=col, lw=1.2, label=names[key])
            e = err[~np.isnan(err)]
            if len(e):
                print(f"{key:8s}: forecast minus measured in the window: mean {e.mean():+.1f} ppm, "
                      f"largest {e[np.abs(e).argmax()]:+.1f} ppm, RMSE {np.sqrt((e ** 2).mean()):.1f} ppm ({len(e)} forecasts)")
        dx.axhline(0.0, color="k", lw=1)
        dx.set_ylabel("forecast minus\nmeasured [ppm]")
        dx.set_title("difference: forecast made 3 min earlier minus measured CO2 (above 0: forecast too high)", fontsize=9, loc="left")
        dx.grid(alpha=0.25)

    # the moment the measured mean reaches the limit (first time in the window)
    hit = np.where((pm >= a.limit) & (xs >= lo) & (xs <= hi) & d["valid"])[0]
    t_hit = t[hit[0]] if len(hit) else None
    whole_day = (hi - lo).total_seconds() > 7200
    if t_hit is not None and not whole_day:
        for axx in top:
            axx.axvline(local(t_hit), color="tab:red", lw=1.3, ls="--")
        ax.plot([], [], color="tab:red", lw=1.3, ls="--", label=f"limit reached ({local(t_hit):%H:%M:%S})")
    if whole_day:
        # every event of the warning test (as in real_warn.py): a run of forecast times with the mean below the limit that reach it
        # within the horizon. The line is at the moment the limit is reached (the first row of the run, plus its first hit step).
        hitm = d["tm"] >= a.limit
        first = np.where(hitm.any(1), hitm.argmax(1), 0)
        is_ev = d["valid"] & (d["now"] < a.limit) & (d["real_max"] >= a.limit)
        up, prev_t = [], None
        for i in range(len(t)):
            if is_ev[i] and (prev_t is None or t[i] - prev_t > 1.5 * 30.0):
                up.append((i, t[i] + rw.FC_STEP * (first[i] + 1)))
            prev_t = t[i] if is_ev[i] else None
        up = [(i, tt) for i, tt in up if lo <= local(tt) <= hi]
        for i, tt in up:
            for axx in top:
                axx.axvline(local(tt), color="tab:red", lw=1.0, ls="--")
        if up:
            ax.plot([], [], color="tab:red", lw=1.0, ls="--", label="measured mean reaches the limit")
        print("rises through the limit at: " + ", ".join(f"{local(tt):%H:%M:%S}" for _, tt in up))

    for yi, (key, k2, col) in enumerate(ROWS[::-1]):
        use = d["valid"] & (d["now"] < a.limit) & (xs >= lo) & (xs <= hi)
        warn = use & (d[k2] >= a.limit)
        bars = [(mdates.date2num(local(v - 15.0)), 30.0 / 86400.0) for v in t[warn]]
        bx.broken_barh(bars, (yi - 0.35, 0.7), facecolors=col, alpha=0.85)
        lead = ""
        if t_hit is not None:
            before = t[warn & (t < t_hit) & (t >= t_hit - h)]
            if len(before):
                lead = f"first warning {local(before.min()):%H:%M:%S}, {t_hit - before.min():.0f} s before the limit"
            else:
                lead = "no warning in the 3 min before the limit"
        print(f"{key:8s}: {int(warn.sum())} warning times in the window; {lead}")
    bx.set_yticks(range(len(ROWS)))
    bx.set_yticklabels([("mixed" if r[0] == "average" else r[0]) for r in ROWS[::-1]])
    bx.set_ylim(-0.7, len(ROWS) - 0.3)
    bx.set_xlabel("time of day [local time]")
    bx.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    bx.set_title("forecast times with a warning (margin 0)", fontsize=9, loc="left")
    bx.grid(alpha=0.25, axis="x")
    ax.set_xlim(lo, hi)
    ax.set_ylabel("CO2 [ppm]")
    ax.set_title(f"{day:%A %d %B %Y}, limit {a.limit:g} ppm", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right" if (hi - lo).total_seconds() > 7200 else "upper left", frameon=True)   # a whole day: legend on the quiet right side
    fig.tight_layout()
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight", facecolor="white")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
