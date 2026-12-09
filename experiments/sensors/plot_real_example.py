"""
Simple picture for real days: a few panels, ONE limit, only the model (no trend line, no other rules).
Each panel is one time window of one real day (.npz files of real_check.py --save-rows, see plot_real_events.py).
  black line     CO2 in the room (mean of the wall stations, measured)
  blue line      what the model said 3 min earlier (the forecast for each moment, drawn at the moment it was meant for)
  dotted line    the limit
  green bar      a warning that came in time: it starts when the model first warned and ends when the limit was reached
  red cross      the limit was reached and the model gave no warning before
  orange bar     false warning (the model warned, the limit was not reached within 3 min)
The model warns when its forecast for the next 3 min reaches the limit (margin 0, nothing tuned).
Usage: python plot_real_example.py --limit 800 --panel "day.npz|07:00|12:30|4 Dec, people arrive" --panel "..." --out example.png
"""
import argparse
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

import plot_real_events as pe
import real_warn as rw


def utc(x):
    return datetime.fromtimestamp(float(x), timezone.utc).replace(tzinfo=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", action="append", required=True, help='"file.npz|HH:MM|HH:MM|title" (times UTC)')
    ap.add_argument("--limit", type=float, default=800.0)
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--out", default="real_example.png")
    ap.add_argument("--cols", type=int, default=0, help="panels per row (default: all in one row)")
    ap.add_argument("--dpi", type=int, default=140)
    ap.add_argument("--suptitle", default="", help="one line above all panels, e.g. the totals of the whole days")
    a = ap.parse_args()

    n = len(a.panel)
    cols = a.cols if a.cols > 0 else n
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6.0 * cols, 4.9 * rows), squeeze=False)
    for extra in axes.flatten()[n:]:
        extra.axis("off")
    for ax, spec in zip(axes.flatten(), a.panel):
        f, t_lo, t_hi, title = spec.split("|", 3)
        z = np.load(f)
        d = rw.load(f)
        order = np.argsort(z["t"])
        t, pm, fm = z["t"][order], z["pm"][order], z["fm"][order]
        h = fm.shape[1] * rw.FC_STEP
        day = utc(t[0]).date()
        lo = datetime.strptime(f"{day} {t_lo}", "%Y-%m-%d %H:%M")
        hi = datetime.strptime(f"{day} {t_hi}", "%Y-%m-%d %H:%M")
        ok = d["valid"] & ~np.isnan(fm[:, -1])
        xs = np.array([utc(v) for v in t])
        sel = ok & (xs >= lo) & (xs <= hi)
        # lines are broken where the data has a gap of more than 90 s (no line across missing data)
        ts, ys, fs = t[sel], pm[sel], fm[sel][:, -1]
        cut = np.where(np.diff(ts) > 90.0)[0] + 1
        ts2, ys2, fs2 = np.insert(ts, cut, np.nan), np.insert(ys, cut, np.nan), np.insert(fs, cut, np.nan)
        ax.plot([utc(v) if v == v else np.datetime64("NaT") for v in ts2], ys2, color="k", lw=1.8,
                label="CO2 in the room (measured)")
        ax.plot([utc(v + h) if v == v else np.datetime64("NaT") for v in ts2], fs2, color="tab:blue", lw=1.3, alpha=0.9,
                label="model forecast, made 3 min earlier")
        ax.axhline(a.limit, color="k", lw=1, ls=":")
        ev = pe.find_events(d, a.limit, a.margin, 30.0)
        got = miss = 0
        last_note = None
        for e in ev["real"]:
            th = utc(e["t_hit"])
            if not (lo <= th <= hi):
                continue
            if e["found"]:
                ax.axvspan(utc(e["t_hit"] - e["lead"]), th, color="tab:green", alpha=0.35, lw=0,
                           label="warning in time (bar = warning time)" if not got else None)
                if last_note is None or (th - last_note).total_seconds() > 300:
                    ax.annotate(f"warning {e['lead']:.0f} s\nbefore the limit", (utc(e["t_hit"] - e["lead"] / 2), 1.0),
                                xycoords=("data", "axes fraction"), xytext=(0, -26), textcoords="offset points",
                                ha="center", fontsize=9, color="darkgreen", zorder=6,
                                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
                    last_note = th
                got += 1
            else:
                ax.plot(th, a.limit, "X", color="tab:red", ms=13, mec="k", zorder=5,
                        label="limit reached, no warning" if not miss else None)
                miss += 1
        fa = 0
        for lo_t, hi_t in ev["fa"]:
            if lo <= utc(lo_t) <= hi:
                ax.axvspan(utc(lo_t), utc(hi_t), color="tab:orange", alpha=0.45, lw=0,
                           label="false warning" if not fa else None)
                fa += 1
        ax.set_xlim(lo, hi)
        ax.set_title(f"{title}\nWarned before {a.limit:g} ppm: {got} of {got + miss}   |   False warnings: {fa}", fontsize=11)
        ax.set_ylabel("CO2 [ppm]")
        ax.set_xlabel("time of day [UTC]")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=2, frameon=False)
        print(f"{title}: {got} found, {miss} missed, {fa} false in the window")
    if a.suptitle:
        fig.suptitle(a.suptitle, fontsize=12, y=1.04)
    fig.tight_layout()
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
