"""
Whole-day picture for real days, in local time, with the lectures of room 1-130 as grey blocks.
One panel per day file (.npz files of real_check.py --save-rows, see plot_real_events.py). Same lines and bars as plot_real_example.py:
  black line     CO2 in the room (mean of the wall stations, measured)
  blue line      what the model said 3 min earlier (the forecast for each moment, drawn at the moment it was meant for)
  dotted line    the limit
  green bar      a warning that came in time: it starts when the model first warned and ends when the limit was reached
  red cross      the limit was reached and the model gave no warning before
  orange bar     false alarm (the model warned, the limit was not reached within 3 min)
  grey block     a lecture of the M.Sc. High Integrity Systems in room 1-130 (timetable WS 2026/27, status 20.11.2026);
                 other courses may use the room too, so a rise of the CO2 outside the blocks is not an error
  purple block   a teaching period of the timetable (Monday to Friday) in which the programme has no lecture in room 1-130
                 (timing only; --no-periods switches it off). The six periods are 08:15, 10:00, 11:45, 14:15, 16:00 and 17:45.
The times are local time (Frankfurt). The data files hold absolute times, so the conversion is exact (winter time = UTC + 1 h).
The timetable has only the lectures of this one study programme. Other courses may also use the room.
The model warns when its forecast for the next 3 min reaches the limit (margin 0 unless --margin is given, nothing tuned).
Usage: python plot_real_day.py day_2026-12-04.npz day_2026-12-09.npz --limit 800 --out real_day_800.png
       python plot_real_day.py day.npz --from 08:00 --to 19:15 --no-blocks
"""
import argparse
from datetime import datetime, timedelta, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

import plot_real_events as pe
import real_warn as rw

try:
    from zoneinfo import ZoneInfo
    LOCAL = ZoneInfo("Europe/Berlin")
    LOCAL.utcoffset(datetime(2026, 12, 1))          # fails without the time zone database (some Windows installs)
except Exception:
    LOCAL = timezone(timedelta(hours=1))            # winter time, right for all days of this thesis (Nov and Dec)

# Lectures in room 1-130 of the M.Sc. High Integrity Systems, 1st semester (timetable WS 2026/27, status 20.11.2026).
# weekday (0 = Monday) -> list of (start, end, label), local time. Only entries whose room is 1-130.
TIMETABLE = {
    0: [("14:15", "15:45", "ML L"), ("16:00", "17:30", "ML E")],
    2: [("10:00", "11:30", "AFM E"), ("11:45", "13:15", "AFM E")],
    3: [("10:00", "11:30", "Mathe Upd. L"), ("11:45", "13:15", "SCS L")],
    4: [("08:15", "09:45", "POS L")],
}
# teaching periods of the timetable (the hours of the first column), the same on every weekday
PERIODS = [("08:15", "09:45"), ("10:00", "11:30"), ("11:45", "13:15"), ("14:15", "15:45"), ("16:00", "17:30"), ("17:45", "19:15")]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def local(x):
    """absolute time (unix seconds) -> local time of day as a naive datetime"""
    return datetime.fromtimestamp(float(x), timezone.utc).astimezone(LOCAL).replace(tzinfo=None)


def at(day, hhmm):
    return datetime.strptime(f"{day} {hhmm}", "%Y-%m-%d %H:%M")


def broken(ts, ys, gap=90.0):
    """insert NaN where the data has a gap of more than `gap` s (no line across missing data)"""
    cut = np.where(np.diff(ts) > gap)[0] + 1
    return np.insert(ts, cut, np.nan), np.insert(ys, cut, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="one .npz file per day")
    ap.add_argument("--limit", type=float, default=800.0)
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--from", dest="t_from", default="08:00", help="start of the picture, local time (default 08:00)")
    ap.add_argument("--to", dest="t_to", default="19:15", help="end of the picture, local time (default 19:15)")
    ap.add_argument("--no-blocks", action="store_true", help="do not draw the lectures")
    ap.add_argument("--no-periods", action="store_true", help="do not draw the teaching periods without a lecture in room 1-130")
    ap.add_argument("--out", default="real_day.png")
    ap.add_argument("--dpi", type=int, default=140)
    a = ap.parse_args()

    n = len(a.files)
    fig, axes = plt.subplots(n, 1, figsize=(13.0, 3.9 * n), squeeze=False)
    for ax, f in zip(axes[:, 0], a.files):
        z = np.load(f)
        d = rw.load(f)
        order = np.argsort(z["t"])
        t, pm, fm = z["t"][order], z["pm"][order], z["fm"][order]
        h = fm.shape[1] * rw.FC_STEP
        day = local(t[0]).date()
        lo, hi = at(day, a.t_from), at(day, a.t_to)
        ok = d["valid"] & ~np.isnan(fm[:, -1])
        xs = np.array([local(v) for v in t])
        sel = ok & (xs >= lo - timedelta(seconds=h)) & (xs <= hi)
        ts, ys, fs = t[sel], pm[sel], fm[sel][:, -1]
        ts_m, ys_m = broken(ts, ys)
        _, fs_m = broken(ts, fs)
        nat = np.datetime64("NaT")
        ax.plot([local(v) if v == v else nat for v in ts_m], ys_m, color="k", lw=1.5, label="CO2 in the room (measured)")
        ax.plot([local(v + h) if v == v else nat for v in ts_m], fs_m, color="tab:blue", lw=1.1, alpha=0.9,
                label="model forecast, made 3 min earlier")
        ax.axhline(a.limit, color="k", lw=1, ls=":")

        blocks = 0
        if not a.no_blocks and not a.no_periods and day.weekday() < 5:
            used = [(s, e) for s, e, _ in TIMETABLE.get(day.weekday(), [])]
            first = True
            for s, e in PERIODS:
                if (s, e) in used:
                    continue
                ax.axvspan(at(day, s), at(day, e), color="tab:purple", alpha=0.22, lw=0,
                           label="teaching period without a lecture in room 1-130 (timetable)" if first else None)
                first = False
        if not a.no_blocks:
            for s, e, lab in TIMETABLE.get(day.weekday(), []):
                b0, b1 = at(day, s), at(day, e)
                ax.axvspan(b0, b1, color="0.55", alpha=0.20, lw=0,
                           label="lecture of M.Sc. High Integrity Systems in room 1-130 (timetable)" if not blocks else None)
                ax.annotate(lab, (b0 + (b1 - b0) / 2, 0.0), xycoords=("data", "axes fraction"), xytext=(0, 5),
                            textcoords="offset points", ha="center", fontsize=8, color="0.25", zorder=6)
                blocks += 1

        ev = pe.find_events(d, a.limit, a.margin, 30.0)
        got = miss = fa = 0
        for e in ev["real"]:
            th = local(e["t_hit"])
            if not (lo <= th <= hi):
                continue
            if e["found"]:
                ax.axvspan(local(e["t_hit"] - e["lead"]), th, color="tab:green", alpha=0.45, lw=0,
                           label="warning in time (bar = warning time)" if not got else None)
                got += 1
            else:
                ax.plot(th, a.limit, "X", color="tab:red", ms=11, mec="k", zorder=5,
                        label="limit reached, no warning" if not miss else None)
                miss += 1
        for lo_t, hi_t in ev["fa"]:
            if lo <= local(lo_t) <= hi:
                ax.axvspan(local(lo_t), local(hi_t), color="tab:orange", alpha=0.5, lw=0,
                           label="false alarm" if not fa else None)
                fa += 1

        ax.set_xlim(lo, hi)
        ax.set_title(f"{WEEKDAYS[day.weekday()]} {day:%d %B %Y}   |   warned before {a.limit:g} ppm: {got} of {got + miss}"
                     f"   |   false alarms: {fa}", fontsize=11)
        ax.set_ylabel("CO2 [ppm]")
        ax.set_xlabel("time of day [local time]")
        ax.xaxis.set_major_locator(mdates.HourLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, -0.22), ncol=3, frameon=False)
        print(f"{f}: {WEEKDAYS[day.weekday()]} {day}, {blocks} lecture blocks, {got} found, {miss} missed, {fa} false")
    fig.tight_layout()
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight", facecolor="white")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
