"""
simulator/new_scenarios.py -- five NEW scenarios for Phase 2 (N1-N5).
Written 17 Dec 2026.

Locked BEFORE any of them was built or run: the situations, the recordings
and the expected outcome of each. Fusion is NOT tuned on these. It runs with
the frozen v3 settings (core/fusion.py, core/alerts.py), unchanged.

Same recipe as every other scenario: real WEDA-FALL wrist motion from the
test people the models never trained on, synthetic still periods, synthetic
heart rate and PPG, and the 30 s resting lead-in. Recordings are repetition 3
where the person has one (U21 and U22 only have two).

What is new compared with the 37 earlier cases:
  N1  two falls in one scenario (does the system re-arm after a cleared alert)
  N2  a fall two minutes before night starts (the lie runs into night hours)
  N3  a collapse while walking with the heart rate falling first
  N4  heart rate stays high after walking stops (walking no longer explains it)
  N5  jogging, a stumble and a jump with a high heart rate (vigorous, no fall)

  ID  situation                                                   expected
  N1  U07 walks, forward slip (F01), 6 s down, gets up, walks,     caregiver
      then a backward slip (F03) and lies still 2 min
  N2  U10 walks at 21:58, lateral slip (F02), still 2.5 min        caregiver
  N3  U08 walks, HR falls 78 -> 45 over 8 s, trip fall (F04),      caregiver
      HR stays near 48, still 2 min
  N4  U29 (elderly) walks with HR 120, sits down, sits still       check-in or alert
      2 min with HR still 120                                      (provisional: HR
                                                                   thresholds)
  N5  U04 jogs (HR 135), stumbles, jumps to reach, walks           nothing
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import loader_weda as weda  # noqa: E402
from simulator.scenarios import Library  # noqa: E402
from simulator.test_scenarios import TBuilder  # noqa: E402

R = 3          # repetition used for the young test people


def N1(lib):
    b = TBuilder(lib, 31).record("U07", "D01", R).record("U07", "F01", R)
    b.still(6, "on the floor (synthetic)")
    b.record("U07", "D04", R).record("U07", "D01", R).record("U07", "D01", 2)
    b.record("U07", "F03", R).still(120)
    t1 = b.events[0]["t"]
    t2 = b.events[-1]["t"]
    return b.build("N1", "N1: two falls, second one with a long lie",
                   "Walking, a forward slip, 6 s on the floor, gets up and walks, then a "
                   "backward slip and 2 min without moving.",
                   [(0, 76), (t1, 82), (t1 + 15, 94), (t2 - 5, 86), (t2 + 30, 98),
                    (t2 + 120, 96)])


def N2(lib):
    b = TBuilder(lib, 32).record("U10", "D01", R).record("U10", "F02", R).still(150)
    t = b.impact_t()
    return b.build("N2", "N2: fall just before night",
                   "Starts 21:58: walking, a lateral slip, then 2.5 min still. The lie "
                   "runs past 22:00 into night hours.",
                   [(0, 74), (t, 80), (t + 30, 94), (t + 150, 92)], clock="21:58")


def N3(lib):
    b = TBuilder(lib, 33).record("U08", "D01", R).record("U08", "F04", R).still(120)
    t = b.impact_t()
    return b.build("N3", "N3: collapse while walking, heart rate falls first",
                   "Walking, heart rate falls from 78 to 45 over 8 s, a forward fall, "
                   "then 2 min still with heart rate near 48.",
                   [(0, 78), (max(t - 8, 0), 78), (t, 45), (t + 30, 48), (t + 120, 50)])


def N4(lib):
    b = TBuilder(lib, 34).record("U29", "D01", R).record("U29", "D01", 2)
    b.record("U29", "D04", R).still(120, "sitting quietly (synthetic)")
    t0 = b.truth[1]["start"]
    ts = b.truth[-1]["start"]
    return b.build("N4", "N4: heart rate stays high after walking stops (elderly)",
                   "Walking with heart rate 120, sits down, then sits still for 2 min "
                   "with heart rate still 120.",
                   [(0, 80), (t0, 80), (t0 + 10, 120), (ts + 120, 120)])


def N5(lib):
    b = TBuilder(lib, 35)
    for code in ("D02", "D07", "D08", "D01"):
        b.record("U04", code, R)
    t0 = b.truth[1]["start"]
    return b.build("N5", "N5: jogging, a stumble and a jump",
                   "Jogging with heart rate 135, a stumble, a jump to reach something, "
                   "walking. Vigorous movement, no fall: nothing should be raised.",
                   [(0, 78), (t0, 80), (t0 + 15, 135), (b.now - 10, 118), (b.now, 112)])


NEW = {
    "N1": dict(f=N1, short="two falls, then long lie", expected=("caregiver",)),
    "N2": dict(f=N2, short="fall just before night", expected=("caregiver",)),
    "N3": dict(f=N3, short="collapse while walking, low HR", expected=("caregiver",)),
    "N4": dict(f=N4, short="HR high after walking stops", expected=("check-in", "alert")),
    "N5": dict(f=N5, short="jogging, stumble, jump", expected=("nothing",)),
}
PROVISIONAL = {"N4"}


def build_new(nid, root=weda.DEFAULT_ROOT):
    return NEW[nid]["f"](Library(root))
