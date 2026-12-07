"""
Compares result folders of run_real_correct.sh (AUTO=1) in one table, for example the variants of run_real_auto_grid.sh.

Reads in every folder
  summary.txt   the error of the station mean over the next 3 min, all samples of all days (real_correct.py)
  <date>.txt    the warning test of real_check.py: for every limit the real events, found, and the false-alarm episodes of the
                model with automatic people and doors, of the trend rule and of persistence
(the margin of every predictor is chosen on the same samples, so the warning numbers are optimistic; they are fair between variants)

Usage: python compare_auto.py <folder> [<folder> ...]
"""
import glob
import os
import re
import sys

LIM = re.compile(r"limit (\d+) ppm:")
LINE = re.compile(r"^\s+(persistence|trend|model drop, speed 0, auto people).*?\| as events: (\d+)/(\d+) real events found, "
                  r"(\d+) false-alarm episodes \(longest ([\d.]+) min\)")


def errors(folder):
    path = os.path.join(folder, "summary.txt")
    out = {}
    if not os.path.exists(path):
        return out
    on = False
    for line in open(path, encoding="utf-8", errors="replace"):
        if "all samples (" in line:
            on = True
            continue
        if on and "samples with an open window" in line:
            break
        if on:
            for key, label in (("persistence", "persistence (now)"), ("trend", "trend (now + slope"),
                               ("model", "model, as it is")):
                if line.strip().startswith(label):
                    out[key] = float(line.split()[-1])
    return out


def warnings(folder):
    res = {}
    for f in sorted(glob.glob(os.path.join(folder, "20??-??-??.txt"))):
        limit = None
        for line in open(f, encoding="utf-8", errors="replace"):
            m = LIM.search(line)
            if m:
                limit = int(m.group(1))
                continue
            m = LINE.match(line)
            if m and limit is not None:
                who = {"persistence": "persistence", "trend": "trend", "model drop, speed 0, auto people": "model"}[m.group(1)]
                r = res.setdefault(limit, {}).setdefault(who, [0, 0, 0, 0.0])
                r[0] += int(m.group(2))
                r[1] += int(m.group(3))
                r[2] += int(m.group(4))
                r[3] = max(r[3], float(m.group(5)))
    return res


def main():
    folders = sys.argv[1:]
    if not folders:
        print(__doc__)
        return 1
    print("station mean, error over the next 3 min [ppm], all samples of all days (automatic people and doors)")
    print(f"{'variant':44s} {'persistence':>12s} {'trend':>8s} {'model':>8s}")
    for f in folders:
        e = errors(f)
        print(f"{os.path.basename(f.rstrip('/')):44s} " + " ".join(f"{e.get(k, float('nan')):{w}.2f}" for k, w in
                                                                 (("persistence", 12), ("trend", 8), ("model", 8))))
    print("\nwarnings, all days together: false-alarm episodes (separate stretches of wrong warnings), real events found")
    print(f"{'variant':44s} {'limit':>6s} {'events':>7s} {'found':>6s} {'model':>6s} {'trend':>6s} {'persist.':>8s} {'longest model [min]':>20s}")
    for f in folders:
        w = warnings(f)
        for limit in sorted(w):
            d = w[limit]
            if "model" not in d:
                continue
            print(f"{os.path.basename(f.rstrip('/')):44s} {limit:6d} {d['model'][1]:7d} {d['model'][0]:6d} {d['model'][2]:6d} "
                  f"{d.get('trend', [0, 0, 0, 0])[2]:6d} {d.get('persistence', [0, 0, 0, 0])[2]:8d} {d['model'][3]:20.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
