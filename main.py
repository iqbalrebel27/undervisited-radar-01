#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Despiked Logistic Radar -- an original forecaster built from the 12 public
practice snapshots of this competition (see README.md).

Method in one line: despike each game's daily visits, score every eligible
game (< 25,000 visits) with a fitted logistic regression on 10 momentum /
engagement features, infer the week type from the established games, and
return the top-k picks (k = 0 / 3 / 6 / 10 by week type) above a floor.

Deterministic: no randomness, weights are constants, ties break by game id.
Standard library only. Reads /input/<id>.in, writes /output/<id>.out
(or argv input/output when given, for local testing).
"""

import glob
import json
import math
import os
import sys
from statistics import median

# --- Fitted logistic-regression constants (fit on the 12 practice snapshots,
# plain logistic regression, L2 lambda=5, no class weights). -----------------
W = [-5.210434, 0.20388, 0.364407, 0.35863, 0.212065, -0.483428,
     0.361798, 0.439993, 0.33212, 0.268121, 0.769674]  # intercept first
MU = [0.034822, 4.545933, 0.052467, 0.694935, 3.572775,
      0.127312, 4.530937, 8.059432, 0.001909, 0.200147]
SD = [0.464118, 1.50915, 0.029847, 0.387407, 1.581743,
      0.333322, 1.511284, 1.316321, 0.027779, 2.343391]

ELIGIBLE_MAX_VISITS = 25000
P_FLOOR = 0.02

# Week-type thresholds on the median log level-ratio of ineligible games.
T_NONE = -0.15
T_QUIET = -0.05
T_VIRAL = 0.12
K_BY_WEEK = {"none": 0, "quiet": 3, "normal": 6, "viral": 10}


def despike(daily):
    """Replace any day above 2.5x the median nonzero day with that median.

    A single spike day inflates level and fake slope; the median is the
    game's typical day, so capping at the median kills the spike while
    keeping genuine sustained growth intact.
    """
    nonzero = [v for v in daily if v > 0]
    if not nonzero:
        return list(daily)
    med = median(nonzero)
    if med <= 0:
        return list(daily)
    cap = 2.5 * med
    return [med if v > cap else v for v in daily]


def growth_feature(daily, nonzero):
    """Log ratio of the median of the last k nonzero days to the first k.

    k = 5 on a full 14-day snapshot (growth is 0 when fewer than 8 nonzero
    days: too little history to trust a trend); on a shorter snapshot
    (the brief's example has 7 days) k = min(5, len // 2).
    """
    n = len(daily)
    if n >= 14:
        if len(nonzero) < 8:
            return 0.0
        k = 5
    else:
        k = min(5, n // 2)
    if len(nonzero) == 0 or k <= 0:
        return 0.0
    first = median(nonzero[:k])
    last = median(nonzero[-k:])
    if first <= 0 or last <= 0:
        return 0.0
    return math.log(last / first)


def features(game):
    """The 10 model features for one eligible game, in MU/SD order."""
    daily = despike(game["daily_visits"])
    nonzero = [v for v in daily if v > 0]
    visits = game["visits"]
    age = game["days_since_release"]

    growth = growth_feature(daily, nonzero)
    # Log level: median of the last up-to-5 nonzero (despiked) days.
    tail = nonzero[-5:] if nonzero else [0]
    log_level = math.log(max(1.0, median(tail)))
    fav_ratio = (game["favorites"] / visits) if visits > 0 else 0.0
    session = game["avg_session_min"] / 20.0
    log_age = math.log(max(1, age))
    new_launch = 1.0 if age <= 4 else 0.0
    log_last = math.log(max(1.0, daily[-1])) if daily else 0.0
    log_visits = math.log(max(1.0, visits))
    return [growth, log_level, fav_ratio, session, log_age,
            new_launch, log_last, log_visits,
            growth * fav_ratio, growth * log_level]


def breakout_probability(game):
    """P(breakout) from the fitted logistic regression."""
    x = features(game)
    z = W[0]
    for xi, mu, sd, wi in zip(x, MU, SD, W[1:]):
        z += ((xi - mu) / sd) * wi
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def week_type(games):
    """Infer the week kind from established (ineligible) games.

    Median across ineligible games of log(median last 5 days /
    median first 5 days), on despiked series. Viral weeks lift the whole
    platform, nothing-weeks drag it down; the thresholds below separate
    the four kinds cleanly on all 12 practice snapshots.
    """
    ratios = []
    for g in games:
        if g["visits"] < ELIGIBLE_MAX_VISITS:
            continue
        daily = despike(g["daily_visits"])
        if len(daily) < 2:
            continue
        first = median(daily[:5])
        last = median(daily[-5:])
        if first <= 0 or last <= 0:
            continue
        ratios.append(math.log(last / first))
    if not ratios:
        return "normal"
    m = median(ratios)
    if m < T_NONE:
        return "none"
    if m < T_QUIET:
        return "quiet"
    if m < T_VIRAL:
        return "normal"
    return "viral"


def rank(snapshot):
    games = snapshot.get("games", [])
    if not games:
        return []
    kind = week_type(games)
    k = K_BY_WEEK[kind]
    if k == 0:
        return []
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX_VISITS:
            continue
        p = breakout_probability(g)
        if p >= P_FLOOR:
            scored.append((p, g["id"]))
    # Highest probability first; id breaks ties so output is deterministic.
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:k]]


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        inputs = sorted(glob.glob("/input/*.in"))
        if not inputs:
            return 1
        in_path = inputs[0]
        base = os.path.splitext(os.path.basename(in_path))[0]
        out_path = os.path.join("/output", base + ".out")
    try:
        with open(in_path, "r", encoding="utf-8-sig") as f:
            snapshot = json.load(f)
    except (OSError, ValueError) as e:
        print(f"error: cannot read input {in_path}: {e}", file=sys.stderr)
        return 1
    ranked = rank(snapshot)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
