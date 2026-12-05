#!/usr/bin/env python3
"""Self-contained test suite for the Undervisited Radar entry.

Run:  python3 tests/run_tests.py
Exits 0 when every check passes, 1 otherwise. Standard library only;
all data is synthetic (the official dev pack lives in the kit, not here).
"""

import importlib.util
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("radar", ROOT / "main.py")
radar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(radar)

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok  {name}")
    else:
        print(f"FAIL  {name} {detail}")
        FAILURES.append(name)


def game(gid, visits, daily, fav=0, sess=10.0, age=30):
    return {"id": gid, "name": str(gid), "creator": "c", "visits": visits,
            "favorites": fav, "avg_session_min": sess,
            "days_since_release": age, "daily_visits": daily}


GROW = [60, 80, 110, 150, 200, 270, 360, 480, 640, 850, 1130, 1500, 2000, 2650]
GROW2 = [200, 220, 240, 265, 290, 320, 350, 385, 420, 460, 505, 555, 610, 670]


def synthetic():
    """Flat established ballast (week reads 'normal'), plus five eligible
    games of known character: strong grower, moderate grower, flat,
    one-day spiker, decliner."""
    games = [game(f"g9{i:03d}", 60000, [4000] * 14, fav=3000, age=200)
             for i in range(40)]
    games.append(game("g100", sum(GROW), GROW, fav=int(sum(GROW) * 0.09),
                      sess=16.0, age=14))
    games.append(game("g500", sum(GROW2) + 2000, GROW2,
                      fav=int(sum(GROW2) * 0.06), sess=13.0, age=30))
    games.append(game("g200", 3000, [150] * 14, fav=60, sess=8.0, age=40))
    games.append(game("g300", 120 * 13 + 9000, [120] * 13 + [9000],
                      fav=80, sess=7.0, age=40))
    dec = [900, 800, 700, 620, 540, 470, 410, 350, 300, 250, 210, 180, 150, 120]
    games.append(game("g400", sum(dec) + 8000, dec, fav=200, sess=9.0, age=60))
    return {"snapshot_date": "2026-11-01", "games": games}


def contract(snap, ranked):
    """The checker's answer rules: <=10 unique string ids, each an
    eligible game of this snapshot."""
    if not isinstance(ranked, list) or len(ranked) > 10:
        return False
    if len(set(ranked)) != len(ranked):
        return False
    by_id = {}
    for g in snap.get("games", []) if isinstance(snap, dict) else []:
        if isinstance(g, dict) and isinstance(g.get("id"), str):
            by_id[g["id"]] = g.get("visits")
    return all(isinstance(r, str) and r in by_id
               and isinstance(by_id[r], (int, float))
               and by_id[r] < 25000 for r in ranked)


def test_ordering():
    print("synthetic ordering")
    snap = synthetic()
    ranked = radar.rank(snap)
    check("contract holds", contract(snap, ranked), f"ranked={ranked}")
    check("week reads normal, k<=6", len(ranked) <= 6, f"len={len(ranked)}")
    check("strong grower first", ranked[:1] == ["g100"], f"ranked={ranked}")
    check("moderate grower second", ranked[1:2] == ["g500"],
          f"ranked={ranked}")
    check("spiker below both growers",
          ranked.index("g300") > ranked.index("g500"), f"ranked={ranked}")
    check("decliner last of the five",
          ranked[-1] == "g400", f"ranked={ranked}")


def test_week_gates():
    print("week-type gates")
    dec = [6000, 5600, 5200, 4800, 4500, 4200, 3900, 3600, 3400, 3150,
           2900, 2700, 2500, 2300]
    games = [game(f"g9{i:03d}", 90000, dec, fav=3000, age=200)
             for i in range(40)]
    games.append(game("g100", sum(GROW), GROW, fav=1200, sess=16.0, age=14))
    check("nothing-week -> empty list",
          radar.rank({"games": games}) == [])
    rise = [2000, 2100, 2200, 2320, 2440, 2560, 2690, 2830, 2970, 3120,
            3280, 3440, 3610, 3790]
    games = [game(f"g9{i:03d}", 40000, rise, fav=3000, age=200)
             for i in range(40)]
    for j in range(15):
        games.append(game(f"g1{j:02d}", sum(GROW), GROW, fav=1200,
                          sess=16.0, age=14))
    ranked = radar.rank({"games": games})
    check("viral week caps at 10 picks", len(ranked) == 10,
          f"len={len(ranked)}")


def test_edge_cases():
    print("edge cases (never crash, contract holds)")
    junk_rows = [
        None, 42, "x", [], {"visits": 100}, {"id": 7, "visits": 100},
        {"id": "g1"}, {"id": "g2", "visits": "5000"},
        {"id": "g3", "visits": True}, {"id": "g4", "visits": None},
        {"id": "g5", "visits": float("nan"), "daily_visits": [1] * 14},
        {"id": "g6", "visits": float("inf"), "daily_visits": [1] * 14},
        {"id": "g7", "visits": 10 ** 400, "daily_visits": [1] * 14},
        {"id": "g8", "visits": 5000},
        {"id": "g9", "visits": 5000, "daily_visits": None},
        {"id": "g10", "visits": 5000, "daily_visits": "abc"},
        {"id": "g11", "visits": 5000,
         "daily_visits": [None, "x", -5, 0, 3.5] * 3},
        {"id": "g12", "visits": 5000, "daily_visits": []},
        {"id": "g13", "visits": 5000, "daily_visits": [0] * 14},
        {"id": "g14", "visits": 5000, "daily_visits": [7]},
        {"id": "g15", "visits": 5000, "daily_visits": [100] * 30},
        {"id": "g16", "visits": 24999, "daily_visits": [100] * 14,
         "favorites": 10 ** 400},
    ]
    snap = {"games": junk_rows}
    try:
        ranked = radar.rank(snap)
        check("junk rows do not crash", True)
    except Exception as e:  # noqa: BLE001 - the test IS the crash detector
        check("junk rows do not crash", False, f"{type(e).__name__}: {e}")
        return
    ids = {g["id"] for g in junk_rows
           if isinstance(g, dict) and isinstance(g.get("id"), str)}
    check("junk output ids all from snapshot, unique, <=10",
          len(ranked) <= 10 and len(set(ranked)) == len(ranked)
          and all(r in ids for r in ranked), f"ranked={ranked}")
    check("NaN/inf/huge visits never picked",
          not ({"g5", "g6", "g7"} & set(ranked)), f"ranked={ranked}")
    for bad in ({}, {"games": []}, {"games": None}, {"games": "nope"},
                [], None, "junk", 42):
        try:
            out = radar.rank(bad)
            check(f"rank({type(bad).__name__}) -> []", out == [],
                  f"got {out}")
        except Exception as e:  # noqa: BLE001
            check(f"rank({type(bad).__name__}) -> []", False,
                  f"{type(e).__name__}: {e}")
    big = {"games": [game(f"g9{i:03d}", 60000, [4000] * 14, age=200)
                     for i in range(40)]}
    check("all ineligible -> []", radar.rank(big) == [])
    dup = {"games": [game("g1", 5000, GROW, fav=500, age=14),
                     game("g1", 6000, GROW, fav=500, age=14)]}
    out = radar.rank(dup)
    check("duplicate id appears at most once", out.count("g1") <= 1,
          f"out={out}")
    one = {"games": [game("g1", 5000, GROW, fav=500, sess=15.0, age=14)]}
    check("single game snapshot", contract(one, radar.rank(one)))


def test_features():
    print("features")
    g = game("g1", 4200, [100] * 14 + [200] * 14, fav=100, age=60)
    f = radar.features(g)
    check("21 features", len(f) == 21, f"len={len(f)}")
    check("growth7 on a 28-day series is log(2)",
          abs(f[1] - math.log(2.0)) < 1e-9, f"growth7={f[1]}")
    check("model constants aligned",
          len(radar.LOGIT_W) == len(radar.LOGIT_MU)
          == len(radar.LOGIT_SD) == 21
          and all(s > 0 for s in radar.LOGIT_SD))
    bad = [nd for trees in (radar.CLF_TREES, radar.REG_TREES)
           for t in trees for nd in t
           if nd[0] == 0 and not (0 <= nd[1] < 21
                                  and 0 <= nd[3] < len(t)
                                  and 0 <= nd[4] < len(t))]
    check("tree node/feature indices valid", not bad, f"bad={bad[:3]}")


def test_end_to_end():
    print("end to end (subprocess)")
    with tempfile.TemporaryDirectory() as d:
        inp = Path(d) / "case.in"
        inp.write_text(json.dumps(synthetic()), encoding="utf-8")
        blobs = []
        for run in (1, 2):
            outp = Path(d) / f"case{run}.out"
            r = subprocess.run([sys.executable, str(ROOT / "main.py"),
                                str(inp), str(outp)],
                               capture_output=True, text=True, timeout=30)
            check(f"run {run} exits 0", r.returncode == 0,
                  r.stderr[:200])
            blobs.append(outp.read_bytes())
        check("two runs byte-identical", blobs[0] == blobs[1])
        ans = json.loads(blobs[0])
        check("answer is {'ranked': [...]}",
              isinstance(ans, dict) and isinstance(ans.get("ranked"), list))
        bad = Path(d) / "bad.in"
        bad.write_text("this is not json", encoding="utf-8")
        outp = Path(d) / "bad.out"
        r = subprocess.run([sys.executable, str(ROOT / "main.py"),
                            str(bad), str(outp)],
                           capture_output=True, text=True, timeout=30)
        check("malformed input still writes an answer",
              r.returncode == 0 and outp.exists()
              and json.loads(outp.read_text()) == {"ranked": []},
              f"rc={r.returncode}")


def main():
    test_ordering()
    test_week_gates()
    test_edge_cases()
    test_features()
    test_end_to_end()
    if FAILURES:
        print(f"\n{len(FAILURES)} FAILURE(S): {FAILURES}")
        return 1
    print("\nall tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
