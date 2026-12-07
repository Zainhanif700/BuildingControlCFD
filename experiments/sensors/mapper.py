"""
Turns sensor records into the inputs of the forecast model:
  - CO2 of the last 6 minutes at every station (12 values, 30 s apart, ppm above outdoor air)
  - the 8 window speeds and the 2 door states
"""
import numpy as np

import stations as st

STEP = 30.0     # s
N_HIST = 12


def model_inputs(records, t_end, people, max_gap=3 * STEP, open_below=None, interp_gap=None, stations=None):
    """records: list from readers.py. t_end: time of the newest value to use (unix seconds).
    max_gap: oldest a value may be for a grid time [s]. open_below: if given, a window or door counts as open when its
    distance is SMALLER than this [mm] (real stations); if None, open means a distance larger than OPEN_ABOVE_MM.
    interp_gap: if given, a grid time inside a gap of the readings (not longer than this [s]) gets the linear interpolation
    of the two readings around it (both not newer than t_end); if None, the newest older value is used.
    stations: list of stations to use (default: all stations of stations.py)."""
    stations = st.STATIONS if stations is None else stations
    grid = t_end - STEP * np.arange(N_HIST - 1, -1, -1)
    by_station = {}
    for r in records:
        by_station.setdefault(r["station"], []).append(r)

    hist = np.zeros((len(stations), N_HIST), np.float32)
    opened = np.zeros(8, np.float32)
    V = np.zeros(8, np.float32)
    doors = np.zeros(2, np.float32)
    for i, s in enumerate(stations):
        recs = sorted(by_station.get(s.id, []), key=lambda r: r["time"])
        if not recs:
            raise ValueError(f"no data from station {s.name}")
        times = np.array([r["time"] for r in recs])
        for k, g in enumerate(grid):
            # newest value that is not newer than the grid time
            j = int(np.searchsorted(times, g + 1e-6)) - 1
            if j < 0:
                raise ValueError(f"station {s.name}: no value near {g:.0f} s")
            if g - times[j] > max_gap:
                nxt = j + 1
                if interp_gap is None or nxt >= len(times) or times[nxt] > t_end + 1e-6 or times[nxt] - times[j] > interp_gap:
                    raise ValueError(f"station {s.name}: no value near {g:.0f} s")
                w = (g - times[j]) / (times[nxt] - times[j])
                hist[i, k] = (1 - w) * recs[j]["co2"] + w * recs[nxt]["co2"] - st.CO2_OUTDOOR
            else:
                hist[i, k] = recs[j]["co2"] - st.CO2_OUTDOOR

        if s.kind not in ("window", "door"):      # station in the seating area: CO2 only
            continue
        last = recs[int(np.searchsorted(times, t_end + 1e-6)) - 1]
        if open_below is None:
            is_open = last["distance"] is not None and last["distance"] > st.OPEN_ABOVE_MM
        else:
            is_open = last["distance"] is not None and last["distance"] < open_below
        if s.kind == "window":
            speed = last["speed"] or 0.0
            V[s.number - 1] = speed * st.SPEED_FACTOR[s.number] if is_open else 0.0
            opened[s.number - 1] = 1.0 if is_open else 0.0
        else:
            doors[s.number - 1] = 1.0 if is_open else 0.0

    xyz = np.array([[s.x, s.y, s.z] for s in stations], np.float32)
    return {"hist": hist, "xyz": xyz, "V": V, "doors": doors, "open": opened, "people": float(people), "times": grid}
