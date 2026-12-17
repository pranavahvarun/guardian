"""
testing/robustness.py -- Phase 2 updated scenario testing (17 Dec 2026).

    py -m testing.robustness new        N1-N5, clean, once
    py -m testing.robustness new --brief    same run, narrow table for slides
    py -m testing.robustness faults     every scenario under every fault
    py -m testing.robustness all        both
    py -m testing.robustness show       print the saved results (no rerun)
    py -m testing.robustness show --brief   fault study as a narrow grouped table
    py -m testing.robustness summary    rebuild robustness.txt from robustness_runs.csv

Scenario set for the fault study (19): the 7 tuning scenarios, the 7
held-out tests T1-T7 and the 5 new ones N1-N5, each with the expected
outcome that was locked before it was first run (testing/fusion_eval.py,
simulator/new_scenarios.py).

Faults: simulator/faults.py. Fusion and alerts run on the frozen v3 settings;
the script refuses to run if they changed. Packet loss and noise use fixed
seeds, so every number here can be reproduced.

Outputs in testing/outputs/phase2/:
    new_scenarios.txt      N1-N5 results
    robustness_runs.csv    one row per scenario x condition x seed
    robustness.txt         summary per condition
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from core.alerts import replay  # noqa: E402
from testing.fusion_eval import (NEED_CLEAR, PROVISIONAL, TEST, TUNE, frozen_path,  # noqa: E402
                                 judge, level, settings, table)

OUT = ROOT / "testing" / "outputs" / "phase2"
ORDER = {"nothing": 0, "check-in": 1, "alert": 2, "caregiver": 3}


def _check_frozen():
    s = settings()
    fz = json.loads(frozen_path(s.get("version", 1)).read_text())
    if fz["fingerprint"] != s["fingerprint"]:
        sys.exit(f"Settings changed since freezing ({fz['fingerprint']} -> {s['fingerprint']}).")
    return s["fingerprint"]


def _lock_fp():
    src = (ROOT / "simulator" / "new_scenarios.py").read_text()
    return hashlib.sha256(src.split('"""')[1].encode()).hexdigest()[:16]


def scenario_set():
    """name -> (builder, expected, key for NEED_CLEAR / PROVISIONAL)"""
    from simulator.new_scenarios import NEW
    from simulator.new_scenarios import PROVISIONAL as NEW_PROV
    from simulator.scenarios import Library
    from simulator.scenarios import SCENARIOS
    from simulator.test_scenarios import TESTS
    S = {}
    for k, exp in TUNE.items():
        S[k] = (lambda k=k: SCENARIOS[k](Library()), exp)
    for k, exp in TEST.items():
        S[k] = (lambda k=k: TESTS[k]["f"](Library()), exp)
    for k, d in NEW.items():
        S[k] = (lambda f=d["f"]: f(Library()), d["expected"])
    PROVISIONAL.update(NEW_PROV)
    return S


def _first(am, what):
    for e in am.events:
        if e["event"] == what:
            return e["t"]
    return None


def _one(sc, name, exp):
    from simulator.run import run_scenario
    _, wins = run_scenario(sc)
    rows, am = replay(wins, sc.clock)
    r = judge(name, rows, am, dict(events=sc.events), exp, key=name)
    r["got_level"] = level(am)
    r["t_alert"] = _first(am, "alert")
    r["t_caregiver"] = _first(am, "caregiver alerted")
    r["event_t"] = sc.events[0]["t"] if sc.events else None
    return r, am


def _worker(name):
    from simulator import faults
    S = scenario_set()
    build, exp = S[name]
    base = build()
    out = []
    for cond, (_f, _kw, seeds) in faults.CONDITIONS.items():
        for seed in seeds:
            sc = faults.apply(base, cond, seed)
            if sc is None:
                continue
            r, _ = _one(sc, name, exp)
            out.append(dict(scenario=name, condition=cond, seed=seed, expected="/".join(exp),
                            got=r["got"], got_level=r["got_level"], ok=r["ok"],
                            path=r["path"], t_alert=r["t_alert"],
                            t_caregiver=r["t_caregiver"], event_t=r["event_t"],
                            provisional=name in PROVISIONAL))
    print(f"  {name}: {len(out)} runs", flush=True)
    return out


def _brief(res, fp):
    """Narrow table for slides (about 70 characters wide)."""
    L = ["New scenarios N1-N5, first run",
         f"frozen settings {fp[:8]}, expected results locked {_lock_fp()[:8]}", "",
         f"  {'id':3s} {'scenario':31s} {'expected':15s} {'got':10s} result",
         "  " + "-" * 69]
    for r in res:
        nid, short = r["name"].split(" ", 1)
        got = r["got"].split(",")[0]
        ok = ("PASS" if r["ok"] else "FAIL") + ("*" if r["provisional"] else "")
        L.append(f"  {nid:3s} {short:31s} {r['expected']:15s} {got:10s} {ok}")
    n = sum(r["ok"] for r in res)
    L += ["  " + "-" * 69, f"  {n} of {len(res)} as expected",
          "  * heart rate limits 60/100 bpm not yet confirmed"]
    return L


GROUPS = [("none", ["clean"]),
          ("BLE packet loss", ["loss 5%", "loss 10%", "loss 20%", "loss 30%"]),
          ("BLE dropout at the fall", ["dropout 1 s", "dropout 3 s", "dropout 5 s"]),
          ("IMU noise", ["IMU noise low", "IMU noise mid", "IMU noise high"]),
          ("PPG noise", ["PPG noise 0.5", "PPG noise 1.0"]),
          ("band rotated on wrist", ["rotated 20 deg", "rotated 45 deg", "rotated 90 deg"]),
          ("band clock drift", ["clock -2%", "clock +2%", "clock +5%"])]


def _brief_faults():
    """Narrow, grouped table of the saved fault study (for slides)."""
    import pandas as pd
    D = pd.read_csv(OUT / "robustness_runs.csv")
    lvl = {"clean": "-", "IMU noise low": "low", "IMU noise mid": "mid",
           "IMU noise high": "high", "PPG noise 0.5": "0.5x", "PPG noise 1.0": "1.0x"}
    W = 74
    L = ["Fault study: 19 scenarios, each run under simulated band and BLE faults",
         f"frozen settings {_check_frozen()[:8]}, {len(D)} runs in total", "",
         f"  {'fault':24s} {'level':7s} {'runs':>4s}  {'passed':>6s}  {'pass %':>6s}  "
         f"{'missed':>6s}  {'false alarm':>11s}",
         "  " + "-" * W]
    for g, conds in GROUPS:
        for i, c in enumerate(conds):
            d = D[D.condition == c]
            miss = int(((d.expected == "caregiver") & (d.got_level != "caregiver")).sum())
            top = d.expected.map(lambda e: max(ORDER[x] for x in e.split("/")))
            fa = int((d.got_level.map(ORDER) > top).sum())
            level = lvl.get(c, c.split(" ", 1)[1] if " " in c else c)
            if c.startswith("rotated"):
                level = c.split()[1] + " deg"
            L.append(f"  {(g if i == 0 else ''):24s} {level:7s} {len(d):4d}  "
                     f"{int(d.ok.sum()):6d}  {100 * d.ok.mean():5.0f}%  {miss:6d}  {fa:11d}")
        if g != GROUPS[-1][0]:
            L.append("")
    L += ["  " + "-" * W,
          "  passed:      outcome matched the expected result fixed before the run",
          "  missed:      caregiver alert expected but not sent within the scenario",
          "  false alarm: a higher alert level than expected was raised"]
    return L


def run_new(brief=False):
    from simulator.new_scenarios import NEW, build_new
    fp = _check_frozen()
    res = []
    for nid, d in NEW.items():
        sc = build_new(nid)
        for sw in getattr(sc, "swaps", []):
            print(f"  {nid} substituted {sw}")
        r, am = _one(sc, f"{nid} {d['short']}", d["expected"])
        r["provisional"] = nid in {"N4"}
        res.append(r)
    L, n = table(res, f"new: N1-N5 first run, frozen settings {fp}, "
                      f"expectations locked {_lock_fp()}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "new_scenarios.txt").write_text("\n".join(L) + "\n")
    if brief:
        L = _brief(res, fp)
    print("\n".join(L))


def _summary(rows):
    import pandas as pd
    D = pd.DataFrame(rows)
    clean = D[D.condition == "clean"].set_index("scenario")
    L = [f"Robustness study (SIMULATED faults), frozen settings {_check_frozen()}",
         f"{D.scenario.nunique()} scenarios: 7 tuning + 7 held-out (T1-T7) + 5 new (N1-N5)",
         "pass = same outcome level as the locked expectation (and 'cleared' where required)",
         "missed = expected caregiver, no alert at all    late = expected caregiver, alert "
         "raised but too late for the caregiver step before the scenario ended",
         "false = got a higher level than expected (extra check-in, alert or caregiver)",
         "",
         f"  {'condition':16s} {'runs':>5s} {'pass':>5s} {'pass %':>7s} {'missed':>7s} "
         f"{'late':>5s} {'false':>6s}  {'caregiver delay (s)':>19s}  failed cases"]
    for cond in D.condition.unique():
        d = D[D.condition == cond]
        miss = d[(d.expected == "caregiver") & d.got_level.isin(["nothing", "check-in"])]
        late = d[(d.expected == "caregiver") & (d.got_level == "alert")]
        fa = d[(d.expected != "caregiver") & (d.got_level.map(ORDER) >
                                              d.expected.map(lambda e: max(ORDER[x] for x in e.split("/"))))]
        dl = []
        for _, r in d.iterrows():
            c = clean.loc[r.scenario]
            if r.t_caregiver is not None and c.t_caregiver is not None and r.t_caregiver == r.t_caregiver \
                    and c.t_caregiver == c.t_caregiver:
                dl.append(r.t_caregiver - c.t_caregiver)
        med = f"{sorted(dl)[len(dl) // 2]:+.1f}" if dl else "-"
        bad = sorted({f"{r.scenario}" for _, r in d[~d.ok].iterrows()})
        L.append(f"  {cond:16s} {len(d):5d} {int(d.ok.sum()):5d} {100 * d.ok.mean():6.0f}% "
                 f"{len(miss):7d} {len(late):5d} {len(fa):6d}  {med:>19s}  "
                 f"{', '.join(bad) if bad else '-'}")
    L += ["", "  caregiver delay: median vs clean, only runs where both told the caregiver; "
          "+ means later", "  dropout runs only on the scenarios with a fall (10 of 19)"]
    return L


def run_faults(procs=2):
    _check_frozen()
    import pandas as pd
    names = list(scenario_set())
    with Pool(procs) as p:
        parts = p.map(_worker, names)
    rows = [r for part in parts for r in part]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "robustness_runs.csv", index=False)
    L = _summary(rows)
    (OUT / "robustness.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["new", "faults", "all", "show", "summary"])
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--brief", action="store_true", help="narrow table (for slides)")
    a = ap.parse_args(argv)
    if a.mode == "summary":                 # rebuild robustness.txt from the saved runs
        import pandas as pd
        rows = pd.read_csv(OUT / "robustness_runs.csv").to_dict("records")
        for r in rows:
            for k in ("t_alert", "t_caregiver", "event_t"):
                r[k] = None if pd.isna(r[k]) else r[k]
        L = _summary(rows)
        (OUT / "robustness.txt").write_text("\n".join(L) + "\n")
        print("\n".join(L))
        return
    if a.mode == "show" and a.brief:
        print("\n".join(_brief_faults()))
        return
    if a.mode == "show":
        for f in ("new_scenarios.txt", "robustness.txt"):
            print((OUT / f).read_text() if (OUT / f).exists() else f"{f}: not run yet")
        return
    if a.mode in ("new", "all"):
        run_new(a.brief)
    if a.mode in ("faults", "all"):
        run_faults(a.procs)


if __name__ == "__main__":
    main()
