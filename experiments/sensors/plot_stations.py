"""
Plan of classroom 1-130 with the sensor stations (figure of the sensor chapter).
The station positions come from stations.py, the room from experiments/pinn/point_sampler.py.
    python plot_stations.py --out ../../thesis/Figures/sensor_stations.png
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pinn"))
from point_sampler import ROOM_X, ROOM_Y, WINDOWS, DOORS, COLUMNS

import stations as st

BLUE, ORANGE, RED, GREY = "#2b8cdc", "#e88a2a", "#d62728", "#bbbbbb"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sensor_stations.png")
    a = ap.parse_args()

    fig, ax = plt.subplots(figsize=(7.35, 5.25), dpi=200)
    W, H = ROOM_X[1], ROOM_Y[1]
    ax.add_patch(Rectangle((0, 0), W, H, fc="#fafafa", ec="#222222", lw=3, zorder=1))

    for k, (x0, x1, _, _) in enumerate(WINDOWS, 1):
        ax.add_patch(Rectangle((x0, H), x1 - x0, 0.36, fc=BLUE, ec="none", zorder=2, clip_on=False))
        shift = {2: -0.3, 3: 0.3, 5: -0.3, 6: 0.3}.get(k, 0.0)       # neighbours: keep the labels apart
        ax.text((x0 + x1) / 2 + shift, H + 0.62, f"W{k}", ha="center", va="bottom", fontsize=11, fontweight="bold", color="#222222")
    for k, (x0, x1, _, _) in enumerate(DOORS, 1):
        ax.add_patch(Rectangle((x0, -0.18), x1 - x0, 0.36, fc=ORANGE, ec="none", zorder=2, clip_on=False))
        ax.text((x0 + x1) / 2, -0.75, f"Door {k}", ha="center", va="top", fontsize=11, fontweight="bold", color="#222222")
        ax.text((x0 + x1) / 2, -1.35, f"{x1 - x0:.2f} m wide", ha="center", va="top", fontsize=8, color="#555555")
    ax.text(W / 2, -0.75, "door wall", ha="center", va="top", fontsize=10, color=ORANGE)

    for cx, cy, r, _, _ in COLUMNS:
        ax.add_patch(Circle((cx, cy), r, fc=GREY, ec="#555555", lw=1.2, zorder=2))

    # seating area (x 3-12.5 m, y 2-7 m) with the station in the middle
    ax.add_patch(FancyBboxPatch((3.0, 2.0), 9.5, 5.0, boxstyle="round,pad=0,rounding_size=0.3", fc="#fdebcc",
                                ec="#dc9a2a", lw=1.6, ls="--", zorder=1.5))
    ax.text(7.75, 5.8, "Seating area", ha="center", fontsize=13, fontweight="bold", color="#8a5a00")
    ax.text(7.75, 5.25, "9.5 m × 5 m, 20 people", ha="center", fontsize=10, color="#8a5a00")
    ax.plot([7.75], [4.5], marker="*", ms=12, color=RED, mec="white", mew=0.6, zorder=4)
    ax.text(7.75, 3.8, "station in the seating area", ha="center", fontsize=8.5, color="#a01010")

    # wall stations: the real positions
    for s in st.STATIONS:
        ax.plot([s.x], [s.y], "o", ms=5, color=RED, mec="white", mew=0.4, zorder=4)

    ax.annotate("", xy=(W + 0.45, H), xytext=(W + 0.45, 0), arrowprops=dict(arrowstyle="<->", color="#444444", lw=1.2))
    ax.text(W + 0.55, H / 2, f"{H:.2f} m", rotation=90, va="center", ha="left", fontsize=9, backgroundcolor="white")
    ax.annotate("", xy=(W, -2.0), xytext=(0, -2.0), arrowprops=dict(arrowstyle="<->", color="#444444", lw=1.2))
    ax.text(W / 2, -2.0, f"{W:.2f} m", va="center", ha="center", fontsize=9, backgroundcolor="white")
    ax.add_patch(Circle((W + 0.4, -0.75), 0.285, fc=GREY, ec="#555555", lw=1.2, clip_on=False))
    ax.text(W - 0.05, -0.75, "column", ha="right", va="center", fontsize=8.5, color="#444444")

    ax.set_xlim(-0.3, W + 1.0)
    ax.set_ylim(-2.4, H + 1.4)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(a.out, bbox_inches="tight", pad_inches=0.05)
    print("saved", a.out)


if __name__ == "__main__":
    main()
