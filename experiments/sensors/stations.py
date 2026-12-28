"""
Sensor stations in classroom 1-130.
The positions are the ones on the station list of the sensor server website (6 Dec 2026). The window stations
sit above the windows W2..W7 (W1 and W8 have none). The door stations are announced and not installed yet.
The values for the distance sensor and the air speed are still assumed (see below).
"""
import os
from dataclasses import dataclass

Z_STATION = 1.6          # m, height of the forecast plane. The model gets the stations at this height.
Z_MOUNT = 2.8011         # m, real mounting height of the stations (server list). Not used by the model.

# real positions (server list): window wall y = 8.136 m, door wall y = 0.7946 m
WINDOW_Y = 8.136
DOOR_Y = 0.7946

# x of the window stations, in the order W2..W7 of the room plan
WINDOW_X = {2: 4.4116, 3: 5.0951, 4: 7.7933, 5: 9.8080, 6: 10.4987, 7: 13.1970}
DOOR_X = [2.1228, 12.8514]

CLOSED_WINDOWS = [1, 8]  # no station at these windows
CLOSED_DOORS = []        # door 2 can also be open, so it gets a station too (use [2] for the 7-station setup)
if os.environ.get("SENSOR_NO_DOOR2") == "1":      # the 7-station setup (door 2 without a station) for one test
    CLOSED_DOORS = [2]
if os.environ.get("SENSOR_NO_DOORS") == "1":      # the 6-station setup of the real data (no door stations yet)
    CLOSED_DOORS = [1, 2]

# distance sensor: a SMALLER distance than this means the window or door is open.
# Source: the night readings of the real dump (windows closed): 687-806 mm at all six stations, never below 400 mm; the
# readings below 400 mm (80-160 mm) come with a fast CO2 drop on 3 Dec 2026. The sensor team has not measured these
# values and has not confirmed the meaning (7 Dec 2026).
OPEN_BELOW_MM = 400.0
DIST_OPEN_MM, DIST_CLOSED_MM = 120.0, 750.0     # values used for synthetic data

CO2_OUTDOOR = 400.0      # ppm
CO2_NOISE_PPM = 10.0     # noise of the synthetic CO2 values (assumed)

# measured air speed -> speed of the model (full height opening). 1.0 until the real opening size is known.
SPEED_FACTOR = {w: 1.0 for w in range(1, 9)}


@dataclass
class Station:
    id: int
    name: str
    kind: str        # "window" or "door"
    number: int      # window 1..8 or door 1..2
    x: float
    y: float
    z: float = Z_STATION


def all_stations():
    out, i = [], 1
    for w, x in WINDOW_X.items():
        if w not in CLOSED_WINDOWS:
            out.append(Station(i, f"S-W{w}", "window", w, x, WINDOW_Y))
            i += 1
    for d, x in enumerate(DOOR_X, 1):
        if d not in CLOSED_DOORS:
            out.append(Station(i, f"S-D{d}", "door", d, x, DOOR_Y))
            i += 1
    return out


STATIONS = all_stations()

# "What if" test only: virtual stations in the seating area (SEAT_BOX of the simulations is x 3-12.5, y 2-7).
# They do not exist in the room. They show how much one or more sensors in the middle of the room would help.
VIRTUAL_SETS = {
    "1": [(7.75, 4.5)],                                              # middle of the seating area
    "2": [(5.4, 4.5), (10.1, 4.5)],
    "4": [(5.4, 3.25), (10.1, 3.25), (5.4, 5.75), (10.1, 5.75)],
    # one sensor at other places of the seating area
    "front": [(4.0, 4.5)],                                           # blackboard side
    "back": [(11.5, 4.5)],                                           # door 2 side
    "c1": [(4.7935, 4.5711)],                                        # Station-C1 (id 9), position from the dashboard (z 2.10 m)
    "windowside": [(7.75, 6.6)],                                   # towards the window wall
    "doorside": [(7.75, 2.4)],                                       # towards the door wall
    # a grid of 16, to see what many sensors would give
    "16": [(x, y) for y in (2.625, 3.875, 5.125, 6.375) for x in (4.19, 6.56, 8.94, 11.31)],
}


def virtual_stations(n):
    """The virtual stations of one set ("0" = none, "1", "2", "4", "front", ..., "16"), named X<set>_<i>."""
    n = str(n)
    if n == "0":
        return []
    return [Station(100 + i, f"X{n}_{i}", "virtual", i, x, y) for i, (x, y) in enumerate(VIRTUAL_SETS[n], 1)]


def by_name(names):
    """Station objects (real and virtual) for a list of names, e.g. the names saved with a trained model."""
    pool = {s.name: s for s in STATIONS}
    for n in VIRTUAL_SETS:
        pool.update({s.name: s for s in virtual_stations(n)})
    return [pool[name] for name in names]


# Nine stations: the 8 wall stations plus the station in the middle of the seating area. Switched on with the
# environment variable SENSOR_SEAT=1 (for the synthetic lecture and the chain tests of the nine-station model).
if os.environ.get("SENSOR_SEAT") == "1":
    STATIONS = STATIONS + virtual_stations("1")

if __name__ == "__main__":
    for s in STATIONS:
        print(f"{s.id}  {s.name:5s} {s.kind:6s} {s.number}  x = {s.x:5.2f}  y = {s.y:4.2f}  z = {s.z:.2f}")
