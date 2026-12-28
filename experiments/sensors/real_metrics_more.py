"""
More forecast metrics on real days (the same day files that real_warn.py and real_metrics.py read). No new forecasts are made.

Forecasts of the mean CO2 of the wall stations (6 steps of 30 s, 30 s ... 3 min ahead):
  persistence   the CO2 stays as it is now
  trend         the current value continued with the slope of the last 3 min
  model         the sensor model
  mixed         model and trend mixed (the mean of the two)

Part 1  error (ppm): RMSE, MAE and bias (forecast minus measured; bias > 0 means too high) for all 6 steps together and for the
        last step (3 min). Skill score = 1 - RMSE / RMSE of persistence (0: as good as "stays as it is", 1: no error).
Part 2  RMSE for each of the 6 steps (30 s ... 3 min ahead). --steps-out draws it.
Part 3  uncertainty: the days are drawn again and again with replacement (bootstrap, 2000 times, fixed seed) and the RMSE is
        computed each time. Shown: the range that holds 95 % of these values. It shows how much the result depends on which days
        were measured.
Part 4  warning, per limit and rule (trend, model, mixed), margin 0, counted per forecast time (every 30 s, only times with the
        mean below the limit):
          TP warning and the limit is reached within 3 min     FN no warning but the limit is reached
          FP warning but the limit is not reached              TN no warning and not reached
          precision = TP/(TP+FP)   recall = TP/(TP+FN)   F1 = 2 TP/(2 TP + FP + FN)   CSI = TP/(TP+FP+FN)
          false-alarm rate = FP/(FP+TN)
Part 5  the whole trade-off: the margin goes from -50 to 100 ppm (steps of 5). Every margin gives one pair (recall, precision).
        --pr-out draws the curves for the limits of --pr-limits; the dot is margin 0.
Part 6  events (as in real_warn.py, margin 0, sum over the limits): events, found, false alarms (stretches of warnings in a row),
        mean warning time.

Two histories on the same forecast times (for example 6 min and 15 min of history):
  python real_metrics_more.py <files of A> --b <files of B> --label-a "6 min" --label-b "15 min"
  Only the forecast times that both have, with the same measured values (the same stations), are kept (as real_same_rows.py). The
  files of A and B are paired by their file name (<date>.npz). Then all parts run once for A and once for B.

Usage: python real_metrics_more.py day*.npz [--limits 700 800 1000] [--pr-limits 800] [--steps-out steps.png] [--pr-out pr.png]
"""
import argparse
import os
import tempfile
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import real_warn as rw

FORECASTS = ("persistence", "trend", "model", "mixed")
RULES = (("trend", "s_trend"), ("model", "s_model"), ("mixed", "s_avg"))
MARGINS = np.arange(-50.0, 100.1, 5.0)
BOOT = 2000


def day_arrays(path):
    """forecasts and what was measured, rows in time order: dict name -> (rows, 6)"""
    z = np.load(path)
    if "tm" not in z.files:
        raise SystemExit(f"{path}: old file without tm/fm/trm. Make it again with real_check.py --save-rows.")
    o = np.argsort(z["t"])
    pm, tm, fm, trm = (z[k][o] for k in ("pm", "tm", "fm", "trm"))
    f = {"persistence": np.repeat(pm[:, None], tm.shape[1], 1), "trend": trm, "model": fm, "mixed": (fm + trm) / 2.0}
    return f, tm


def error_sums(files):
    """per day: for every forecast sums of e, e^2, |e| and counts, for all steps and for the last step"""
    days = []
    for p in files:
        f, tm = day_arrays(p)
        ok = ~np.isnan(tm)
        d = {}
        for name in FORECASTS:
            e = f[name] - tm
            last = ok[:, -1]
            d[name] = {"all": (np.nansum(e[ok]), np.sum(e[ok] ** 2), np.sum(np.abs(e[ok])), int(ok.sum())),
                       "last": (np.sum(e[last, -1]), np.sum(e[last, -1] ** 2), np.sum(np.abs(e[last, -1])), int(last.sum())),
                       "steps": [(np.sum(e[ok[:, k], k] ** 2), int(ok[:, k].sum())) for k in range(tm.shape[1])]}
        days.append(d)
    return days


def total(days, name, part):
    a = np.array([d[name][part] for d in days], float)
    return a.sum(0)


def part1(days):
    print("Part 1: error of the forecast of the mean CO2 of the wall stations [ppm]")
    print(f"  {'forecast':12s} {'RMSE all':>9s} {'RMSE 3 min':>11s} {'MAE all':>8s} {'MAE 3 min':>10s} {'bias all':>9s} {'bias 3 min':>11s}"
          f" {'skill all':>10s} {'skill 3 min':>12s}")
    rm = {n: (np.sqrt(total(days, n, "all")[1] / total(days, n, "all")[3]), np.sqrt(total(days, n, "last")[1] / total(days, n, "last")[3]))
          for n in FORECASTS}
    for n in FORECASTS:
        a, l = total(days, n, "all"), total(days, n, "last")
        print(f"  {n:12s} {rm[n][0]:9.2f} {rm[n][1]:11.2f} {a[2] / a[3]:8.2f} {l[2] / l[3]:10.2f} {a[0] / a[3]:9.2f} {l[0] / l[3]:11.2f}"
              f" {1 - rm[n][0] / rm['persistence'][0]:10.2f} {1 - rm[n][1] / rm['persistence'][1]:12.2f}")
    print(f"  values: {int(total(days, 'model', 'all')[3])} at all 6 steps, {int(total(days, 'model', 'last')[3])} at the last step")
    return rm


def part2(days, steps_out, title):
    print("\nPart 2: RMSE [ppm] for every forecast step")
    print(f"  {'forecast':12s} " + " ".join(f"{(k + 1) * 30:>6d} s" for k in range(6)))
    curves = {}
    for n in FORECASTS:
        r = []
        for k in range(6):
            s = sum(d[n]["steps"][k][0] for d in days)
            c = sum(d[n]["steps"][k][1] for d in days)
            r.append(np.sqrt(s / c) if c else np.nan)
        curves[n] = r
        print(f"  {n:12s} " + " ".join(f"{v:8.2f}" for v in r))
    if steps_out:
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        style = {"persistence": ("0.4", ":"), "trend": ("tab:brown", "-"), "model": ("tab:blue", "-"), "mixed": ("teal", "-")}
        for n in FORECASTS:
            ax.plot([30 * (k + 1) for k in range(6)], curves[n], marker="o", ms=4, color=style[n][0], ls=style[n][1],
                    label={"mixed": "model and trend mixed"}.get(n, n))
        ax.set_xlabel("forecast step [s ahead]")
        ax.set_ylabel("RMSE [ppm]")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(steps_out, dpi=160, facecolor="white")
        print(f"  saved {steps_out}")


def part3(days):
    print(f"\nPart 3: RMSE with the range of {BOOT} draws of the days (95 % of the draws lie inside)")
    if len(days) < 4:
        print("  fewer than 4 days: not shown")
        return
    rng = np.random.default_rng(1)
    idx = rng.integers(0, len(days), size=(BOOT, len(days)))
    print(f"  {'forecast':12s} {'RMSE all':>9s} {'range':>17s} {'RMSE 3 min':>11s} {'range':>17s} {'skill 3 min':>12s} {'range':>17s}")
    arr = {n: {p: np.array([d[n][p] for d in days], float) for p in ("all", "last")} for n in FORECASTS}

    def rmse(n, p, sel):
        a = arr[n][p][sel].sum(0)
        return np.sqrt(a[1] / a[3])
    full = np.arange(len(days))
    for n in FORECASTS:
        out = []
        for p in ("all", "last"):
            v = np.array([rmse(n, p, s) for s in idx])
            out.append((rmse(n, p, full), np.percentile(v, 2.5), np.percentile(v, 97.5)))
        if n == "persistence":
            sk = "-"
            skr = ""
        else:
            sv = np.array([1 - rmse(n, "last", s) / rmse("persistence", "last", s) for s in idx])
            sk = f"{1 - rmse(n, 'last', full) / rmse('persistence', 'last', full):12.2f}"
            skr = f"{np.percentile(sv, 2.5):.2f} to {np.percentile(sv, 97.5):.2f}"
        print(f"  {n:12s} {out[0][0]:9.2f} {out[0][1]:7.2f} to {out[0][2]:6.2f} {out[1][0]:11.2f} {out[1][1]:7.2f} to {out[1][2]:6.2f} "
              f"{sk:>12s} {skr:>17s}")


def counts(days, key, limit, margin):
    tp = fn = fp = tn = 0
    for d in days:
        use = d["valid"] & (d["now"] < limit)
        warn = d[key] >= limit - margin
        hit = d["real_max"] >= limit
        tp += int((use & warn & hit).sum())
        fn += int((use & ~warn & hit).sum())
        fp += int((use & warn & ~hit).sum())
        tn += int((use & ~warn & ~hit).sum())
    return tp, fn, fp, tn


def ratio(a, b):
    return a / b if b else float("nan")


def part4(rdays, limits):
    print("\nPart 4: warning per forecast time, margin 0")
    print(f"  {'limit':>9s} {'forecast':8s} {'TP':>6s} {'FN':>6s} {'FP':>6s} {'TN':>7s} {'precision':>10s} {'recall':>7s} {'F1':>6s} "
          f"{'CSI':>6s} {'false-alarm rate':>17s}")
    for lim in limits:
        for name, key in RULES:
            tp, fn, fp, tn = counts(rdays, key, lim, 0.0)
            print(f"  {lim:6g} ppm {name:8s} {tp:6d} {fn:6d} {fp:6d} {tn:7d} {ratio(tp, tp + fp):10.2f} {ratio(tp, tp + fn):7.2f} "
                  f"{ratio(2 * tp, 2 * tp + fp + fn):6.2f} {ratio(tp, tp + fp + fn):6.2f} {ratio(fp, fp + tn):17.4f}")


def part5(rdays, limits, pr_out, title):
    print("\nPart 5: precision and recall for margins from -50 to 100 ppm (steps of 5); a larger margin warns earlier and more often")
    cols = {"tab:brown": "trend", "tab:blue": "model", "teal": "mixed"}
    n = len(limits)
    ncol = n if n <= 2 else 2                      # three limits: 2 x 2 panels, the fourth holds the legend (readable in a thesis)
    nrow = -(-(n + (1 if n == 3 else 0)) // ncol)
    fig, axes = (plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.8 * nrow), squeeze=False) if pr_out else (None, None))
    flat = axes.ravel() if pr_out else None
    if pr_out and n == 3:
        flat[3].axis("off")
    for li, lim in enumerate(limits):
        print(f"  limit {lim:g} ppm")
        print(f"    {'forecast':8s} {'margin':>7s} {'precision':>10s} {'recall':>7s} {'F1':>6s}")
        for (name, key), col in zip(RULES, ("tab:brown", "tab:blue", "teal")):
            pts = []
            for m in MARGINS:
                tp, fn, fp, tn = counts(rdays, key, lim, float(m))
                pr, rc = ratio(tp, tp + fp), ratio(tp, tp + fn)
                pts.append((m, pr, rc, ratio(2 * tp, 2 * tp + fp + fn)))
                if m in (-50.0, -25.0, 0.0, 25.0, 50.0, 100.0):
                    print(f"    {name:8s} {m:7.0f} {pr:10.2f} {rc:7.2f} {pts[-1][3]:6.2f}")
            if pr_out:
                ax = flat[li]
                ok = [(p[2], p[1]) for p in pts if not np.isnan(p[1])]
                ax.plot([x for x, _ in ok], [y for _, y in ok], color=col, label={"mixed": "model and trend mixed"}.get(name, name))
                m0 = [p for p in pts if p[0] == 0.0][0]
                if not np.isnan(m0[1]):
                    ax.plot([m0[2]], [m0[1]], "o", color=col, mec="k")
        if pr_out:
            ax = flat[li]
            ax.set_xlabel("recall")
            ax.set_ylabel("precision")
            ax.set_xlim(0, 1.02)
            ax.set_ylim(0, 1.02)
            ax.set_title(f"limit {lim:g} ppm", fontsize=10)
            ax.grid(alpha=0.25)
            if n == 3 and li == 0:
                h, lab = ax.get_legend_handles_labels()
                flat[3].legend(h, lab, fontsize=9, loc="center", title="dot = margin 0 (used in the tables)")
            elif n != 3:
                ax.legend(fontsize=8, loc="lower left")
    if pr_out:
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(pr_out, dpi=160, facecolor="white")
        print(f"  saved {pr_out}")


def part6(rdays, limits):
    print("\nPart 6: events, margin 0, sum over the limits (a rise that reaches several limits counts once for each)")
    print(f"  {'forecast':8s} {'events':>7s} {'found':>6s} {'false alarms':>13s} {'mean warning time [s]':>22s}")
    hmin = rdays[0]["hmin"]
    res = {}
    for name, key in RULES:
        ev = fo = fa = 0
        leads = []
        for lim in limits:
            r = rw.total(rdays, (key, 1, None, 0), lim, 0.0, 30.0, hmin)
            ev += r["ev"]
            fo += r["found"]
            fa += r["fae"]
            leads += r["leads"]
        res[name] = (ev, fo, fa, np.mean(leads) if leads else float("nan"))
        print(f"  {name:8s} {ev:7d} {fo:6d} {fa:13d} {res[name][3]:22.0f}")
    return res


def report(files, label, a):
    print(f"\n=================== {label}: {len(files)} days ===================")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        days = error_sums(files)
        rdays = [rw.load(f) for f in files]
        rm = part1(days)
        part2(days, a.steps_out and a.steps_out.replace(".png", f"_{label.replace(' ', '')}.png") if a.b else a.steps_out,
              f"RMSE of each forecast step ({label} of history)" if a.b else "RMSE of each forecast step")
        part3(days)
        part4(rdays, a.limits)
        part5(rdays, a.pr_limits, a.pr_out and a.pr_out.replace(".png", f"_{label.replace(' ', '')}.png") if a.b else a.pr_out,
              f"precision and recall ({label} of history)" if a.b else "precision and recall for different margins")
        ev = part6(rdays, a.limits)
    return rm, ev


def compare(ra, rb, la, lb):
    """one row per forecast, the two histories side by side (ra, rb = (rmse dict, events dict) of A and B)"""
    print(f"\n=================== {la} and {lb} of history side by side (same forecast times) ===================")
    groups = ("RMSE 3 min [ppm]", "events found", "false alarms", "warning time [s]")
    print(f"  {'':8s} " + "   ".join(f"{g:^18s}" for g in groups))
    print(f"  {'forecast':8s} " + "   ".join(f"{la:>8s} {lb:>9s}" for _ in groups))
    for n in ("trend", "model", "mixed"):
        (ma, ea), (mb, eb) = (ra[0][n], ra[1][n]), (rb[0][n], rb[1][n])
        cells = (f"{ma[1]:8.2f} {mb[1]:9.2f}", f"{ea[1]:8d} {eb[1]:9d}", f"{ea[2]:8d} {eb[2]:9d}", f"{ea[3]:8.0f} {eb[3]:9.0f}")
        print(f"  {n:8s} " + "   ".join(cells))
    print(f"  events: {ra[1]['trend'][0]} for both (sum over the limits). The trend does not use the history, so its row is the same.")


def same_rows(files_a, files_b, tmp):
    """reduce both sets to the forecast times they have in common with the same measured values"""
    def same(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        eq = np.isclose(x, y, rtol=0.0, atol=1e-3) | (np.isnan(x) & np.isnan(y))
        return eq.reshape(len(x), -1).all(1)
    nb = {os.path.basename(p): p for p in files_b}
    out_a, out_b = [], []
    print(f"{'day':12s} {'rows A':>7s} {'rows B':>7s} {'kept':>7s}")
    ta_all = tb_all = kept_all = 0
    for pa in files_a:
        n = os.path.basename(pa)
        if n not in nb:
            print(f"{n[:-4]:12s} missing in B")
            continue
        a, b = np.load(pa), np.load(nb[n])
        ta, tb = np.round(a["t"], 3), np.round(b["t"], 3)
        _, ia, ib = np.intersect1d(ta, tb, return_indices=True)
        keep = same(a["pm"][ia], b["pm"][ib]) & same(a["tm"][ia], b["tm"][ib])
        ia, ib = ia[keep], ib[keep]
        for src, idx, sub, out in ((a, ia, "A", out_a), (b, ib, "B", out_b)):
            os.makedirs(os.path.join(tmp, sub), exist_ok=True)
            q = os.path.join(tmp, sub, n)
            np.savez(q, **{k: src[k][idx] for k in src.files})
            out.append(q)
        print(f"{n[:-4]:12s} {len(ta):7d} {len(tb):7d} {len(ia):7d}")
        ta_all, tb_all, kept_all = ta_all + len(ta), tb_all + len(tb), kept_all + len(ia)
    print(f"{'all days':12s} {ta_all:7d} {tb_all:7d} {kept_all:7d}")
    return out_a, out_b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="day files of A (the only set without --b)")
    ap.add_argument("--b", nargs="+", default=None, help="day files of a second replay (for example 15 min of history)")
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--limits", type=float, nargs="+", default=list(rw.LIMITS))
    ap.add_argument("--pr-limits", type=float, nargs="+", default=[800.0])
    ap.add_argument("--steps-out", default=None, help="picture of the RMSE per step (png)")
    ap.add_argument("--pr-out", default=None, help="picture of the precision-recall curves (png)")
    a = ap.parse_args()
    if a.b:
        with tempfile.TemporaryDirectory() as tmp:
            fa, fb = same_rows(a.files, a.b, tmp)
            if not fa:
                raise SystemExit("no common days")
            ra = report(fa, a.label_a, a)
            rb = report(fb, a.label_b, a)
            compare(ra, rb, a.label_a, a.label_b)
    else:
        report(a.files, a.label_a, a)


if __name__ == "__main__":
    main()
