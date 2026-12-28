"""
Real days: station mean, the 3 min forecast of the model, and which events the model warned about and which it missed.
Reads the .npz files of real_check.py --save-rows (run_real_correct.sh writes them, e.g. ~/real_layout/correct_auto_st_real6g/*.npz).
No model is run, takes seconds. Same event rules as real_warn.py:
  event       the station mean is below the limit now and reaches it within the next 3 min (checks that follow each other = ONE event)
  found       the model forecast maximum reached limit - margin at least once before the mean reached the limit
  missed      no such check
  false       the model warned and the limit was not reached within 3 min (checks that follow each other = ONE episode)
Picture, one row per day (UTC): grey = station mean as measured, blue = model forecast for 3 min ahead (drawn at the time it is
meant for), orange dashed = trend forecast for 3 min ahead, dotted lines = limits, green triangle = event found (text: warning
time before the limit was reached), red cross = event missed, orange band = false-alarm episode of the model.
Usage: python plot_real_events.py day1.npz day2.npz ... [--limits 700 800] [--margin 0] [--out real_events.png]
"""
import argparse
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

import real_warn as rw


def find_events(d, limit, margin, step):
    t, valid, now = d["t"], d["valid"], d["now"]
    warn = valid & (d["s_model"] >= limit - margin)
    is_real = valid & (d["real_max"] >= limit)
    runs = {"real": [], "fa": []}
    cur, last_t = None, None
    for i in range(len(t)):
        if not valid[i] or now[i] >= limit:
            cur = None
            continue
        kind = "real" if is_real[i] else ("fa" if warn[i] else None)
        joined = cur == kind and last_t is not None and t[i] - last_t <= 1.5 * step
        if kind and not joined:
            runs[kind].append([])
        if kind:
            runs[kind][-1].append(i)
        cur, last_t = kind, t[i]
    out = {"real": [], "fa": []}
    for idx in runs["real"]:
        w = [i for i in idx if warn[i]]
        if w:
            # same as real_warn.py: from the first warning to the step of the next 3 min where the mean reaches the limit
            hit = d["tm"][w[0]] >= limit
            lead = rw.FC_STEP * (int(hit.argmax()) + 1) if hit.any() else d["hmin"] * 60.0
            out["real"].append({"t_hit": t[w[0]] + lead, "found": True, "lead": lead})
        else:
            later = np.where((t > t[idx[0]]) & (now >= limit))[0]
            t_hit = t[later[0]] if len(later) else t[idx[-1]] + d["hmin"] * 60.0
            out["real"].append({"t_hit": t_hit, "found": False, "lead": None})
    for idx in runs["fa"]:
        out["fa"].append((t[idx[0]], t[idx[-1]] + step))
    return out


def utc(x):
    return datetime.fromtimestamp(float(x), timezone.utc).replace(tzinfo=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--limits", type=float, nargs="+", default=[700.0, 800.0])
    ap.add_argument("--margin", type=float, default=0.0, help="the model warns when its forecast maximum reaches limit - margin [ppm]")
    ap.add_argument("--step", type=float, default=30.0)
    ap.add_argument("--out", default="real_events.png")
    ap.add_argument("--title", default="")
    a = ap.parse_args()

    fig, axes = plt.subplots(len(a.files), 1, figsize=(12, 3.0 * len(a.files)), squeeze=False)
    tot = {lim: {"ev": 0, "found": 0, "fae": 0, "leads": []} for lim in a.limits}
    print(f"model rule: warn when the forecast maximum reaches limit - {a.margin:g} ppm (same margin for every day and limit)")
    for ax, f in zip(axes[:, 0], a.files):
        z = np.load(f)
        if "tm" not in z.files:
            raise SystemExit(f"{f}: old file without the warning values, run run_real_correct.sh again")
        d = rw.load(f)
        order = np.argsort(z["t"])
        t, pm, fm, trm = z["t"][order], z["pm"][order], z["fm"][order], z["trm"][order]
        h = fm.shape[1] * rw.FC_STEP
        ok = d["valid"] & ~np.isnan(fm[:, -1])
        x_now = [utc(v) for v in t[ok]]
        x_fc = [utc(v + h) for v in t[ok]]
        ax.plot(x_now, pm[ok], color="0.45", lw=1.4, label="station mean (measured)")
        ax.plot(x_fc, trm[ok][:, -1], color="tab:orange", lw=1.0, ls="--", label="trend forecast, 3 min ahead")
        ax.plot(x_fc, fm[ok][:, -1], color="tab:blue", lw=1.2, label="model forecast, 3 min ahead")
        names = {}
        for lim in a.limits:
            ax.axhline(lim, color="k", lw=0.7, ls=":")
            ax.text(x_now[0], lim + 8, f"{lim:g} ppm", fontsize=8, va="bottom")
            ev = find_events(d, lim, a.margin, a.step)
            n_f = sum(e["found"] for e in ev["real"])
            tot[lim]["ev"] += len(ev["real"])
            tot[lim]["found"] += n_f
            tot[lim]["fae"] += len(ev["fa"])
            tot[lim]["leads"] += [e["lead"] for e in ev["real"] if e["lead"] is not None]
            names[lim] = (len(ev["real"]), n_f, len(ev["fa"]))
            for e in ev["real"]:
                if e["found"]:
                    ax.plot(utc(e["t_hit"]), lim, "^", color="tab:green", ms=9, mec="k", zorder=5,
                            label="event found" if "found" not in names else None)
                    names["found"] = 1
                    ax.annotate(f"{e['lead']:.0f} s", (utc(e["t_hit"]), lim), xytext=(0, 9), textcoords="offset points",
                                ha="center", fontsize=8, color="tab:green")
                else:
                    ax.plot(utc(e["t_hit"]), lim, "X", color="tab:red", ms=10, mec="k", zorder=5,
                            label="event missed" if "missed" not in names else None)
                    names["missed"] = 1
            for lo, hi in ev["fa"]:
                ax.axvspan(utc(lo), utc(hi), color="tab:orange", alpha=0.35, lw=0,
                           label="false alarm (model)" if "fa" not in names else None)
                names["fa"] = 1
        day = f.replace("\\", "/").split("/")[-1].replace(".npz", "")
        ax.set_title(day + "   " + ", ".join(f"{lim:g} ppm: {names[lim][0]} events, {names[lim][1]} found, {names[lim][2]} false"
                                             for lim in a.limits), fontsize=9, loc="left")
        ax.set_ylabel("CO2 [ppm]")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.grid(alpha=0.25)
        if ax is axes[0, 0]:
            ax.legend(fontsize=7, ncol=3, loc="upper left")
        for lim in a.limits:
            print(f"{day}  {lim:g} ppm: events {names[lim][0]}, found {names[lim][1]}, false-alarm episodes {names[lim][2]}")
    axes[-1, 0].set_xlabel("time [UTC]")
    if a.title:
        fig.suptitle(a.title)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print("\nall days together")
    for lim in a.limits:
        r = tot[lim]
        ld = r["leads"]
        print(f"  {lim:g} ppm: events {r['ev']}, found {r['found']}, missed {r['ev'] - r['found']}, false-alarm episodes {r['fae']}, "
              f"mean warning time {np.mean(ld) if ld else float('nan'):.0f} s (max {h:g} s)")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
