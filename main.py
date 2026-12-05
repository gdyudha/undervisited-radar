#!/usr/bin/env python3
"""Undervisited Radar: rank games under 25,000 visits by breakout odds.

Reads one snapshot from /input/<id>.in (the harness mounts exactly one
case) and writes {"ranked": [...]} to /output/<id>.out.

Method, fitted on the 12 public practice snapshots shipped in the kit:
- Each game's 14 daily counts get a robust (outlier-downweighted) log-linear
  fit, so a one-day spike that fades does not masquerade as growth. Slopes
  over the full window, the last 7 and the last 5 days, fitted levels,
  window medians, spike ratios, favorites share, session length, age and
  several decaying-growth projections of the next 30 days become features.
- The platform's own drift is read off the established games (25k+ visits):
  their median slope separates viral weeks (drift up) from quiet weeks and
  from weeks where nothing breaks out (drift clearly down), which sets how
  many picks to return -- none at all in a dead week.
- Two gradient-boosted tree ensembles (model.json, fitted weights as data)
  score every eligible game: one trained on the breakout label, one on the
  log of total visits after 30 days. The final ranking weights their
  within-snapshot ranks 3:1 toward the label ensemble, which ranks practice
  breakouts better, and trims trailing picks it rates as near-hopeless.
"""

import bisect
import json
import math
import os
import statistics
import sys


def robust_fit(daily, start=0):
    """Log-linear fit of daily counts from `start`, spikes downweighted."""
    pts = [(i, math.log(x)) for i, x in enumerate(daily) if x > 0 and i >= start]
    if len(pts) < 2:
        level = math.log(daily[-1]) if daily and daily[-1] > 0 else 0.0
        return level, 0.0, len(pts), 0.0
    weights = [1.0] * len(pts)
    intercept = slope = 0.0
    for _ in range(4):
        total_w = sum(weights)
        mean_x = sum(w * p[0] for w, p in zip(weights, pts)) / total_w
        mean_y = sum(w * p[1] for w, p in zip(weights, pts)) / total_w
        denom = sum(w * (p[0] - mean_x) ** 2 for w, p in zip(weights, pts))
        slope = (
            sum(w * (p[0] - mean_x) * (p[1] - mean_y) for w, p in zip(weights, pts)) / denom
            if denom
            else 0.0
        )
        intercept = mean_y - slope * mean_x
        weights = [
            1.0 / (1.0 + ((p[1] - (intercept + slope * p[0])) / 0.35) ** 2) for p in pts
        ]
    resid = math.sqrt(
        sum((p[1] - (intercept + slope * p[0])) ** 2 for p in pts) / len(pts)
    )
    return intercept, slope, len(pts), resid


def median(values):
    return statistics.median(values) if values else 0


def game_features(game, plat_slope, plat_growth):
    daily = list(game["daily_visits"])
    while len(daily) < 14:
        daily = [0] + daily
    visits = game["visits"]
    fav_share = game["favorites"] / max(visits, 1)
    session = game["avg_session_min"]
    age = game["days_since_release"]

    intercept, slope, n_active, resid = robust_fit(daily)
    intercept7, slope7, _, resid7 = robust_fit(daily, start=7)
    _, slope5, _, _ = robust_fit(daily, start=9)
    level = math.exp(min(intercept + slope * 13, 12))
    level7 = math.exp(min(intercept7 + slope7 * 13, 12))

    med3, med5, med7 = median(daily[-3:]), median(daily[-5:]), median(daily[-7:])
    med_prev3, med_first7 = median(daily[-6:-3]), median(daily[:7])
    spike = daily[-1] / max(med3, 1)
    spike_max = max(daily) / max(med7, 1)

    # Staying power (favorites share, session length) slows growth decay.
    stay = 0.5 + 2.0 * fav_share + 0.02 * session
    projections = []
    for growth, decay in [
        (min(max(slope, -0.05), 0.35), 0.97),
        (min(max(slope7, -0.05), 0.35), 0.97),
        (min(max(slope, -0.05), 0.25), 0.99),
        (min(max(slope, 0.0), 0.35), 0.94),
    ]:
        future = sum(
            level * math.exp(growth * t * (decay ** (t * stay))) for t in range(1, 31)
        )
        projections.append(math.log1p(visits + future))

    increases = sum(1 for i in range(1, 14) if daily[i] > daily[i - 1]) / 13
    first_active = next((x for x in daily if x > 0), 0)
    needed_daily = (100000 - visits) / 30

    return [
        math.log1p(visits),
        math.log1p(level),
        math.log1p(level7),
        slope,
        slope7,
        slope5,
        slope7 - slope,
        math.log1p(med3),
        math.log1p(med5),
        math.log1p(med7),
        math.log(max(med3, 1) / max(med_prev3, 1)),
        math.log(max(med7, 1) / max(med_first7, 1)),
        fav_share * 10,
        math.log1p(game["favorites"]),
        session / 10,
        (session / 10) ** 2,
        fav_share * session / 10,
        math.log1p(age),
        1.0 if age <= 2 else 0,
        1.0 if age <= 4 else 0,
        1.0 if age <= 7 else 0,
        1.0 if age >= 30 else 0,
        math.log(max(spike, 0.01)),
        max(math.log(spike) - 0.7, 0),
        math.log(max(spike_max, 0.01)),
        sum(daily) / max(visits, 1),
        n_active / 14,
        resid,
        resid7,
        increases,
        projections[0],
        projections[1],
        projections[2],
        projections[3],
        slope * math.log1p(level),
        slope7 * math.log1p(level7),
        plat_slope * 10,
        plat_growth,
        slope - plat_slope,
        slope7 - plat_slope,
        math.log1p(daily[-1]),
        math.log1p(max(daily)),
        daily[-1] / max(sum(daily), 1),
        math.log1p(min(daily[-3:])),
        math.log(max(needed_daily, 1) / max(level, 1)),
        math.log1p(first_active),
        level / max(visits, 1) * 10,
        med3 / max(visits, 1) * 10,
        1.0 if daily[-1] >= daily[-2] >= daily[-3] else 0,
        sum(1 for x in daily if x == 0) / 14,
    ]


def snapshot_features(games):
    """Features for eligible games plus the platform drift of this week."""
    slopes, growths = [], []
    for game in games:
        if game["visits"] >= 25000:
            _, slope, _, _ = robust_fit(list(game["daily_visits"]))
            slopes.append(slope)
            first7 = median(game["daily_visits"][:7])
            last7 = median(game["daily_visits"][-7:])
            if first7 > 0:
                growths.append(math.log(last7 / first7))
    plat_slope = median(slopes) if slopes else 0.0
    plat_growth = median(growths) if growths else 0.0

    eligible = [g for g in games if g["visits"] < 25000]
    features = [game_features(g, plat_slope, plat_growth) for g in eligible]
    # Within-snapshot percentile ranks for the level, slope and projection.
    for col in (1, 3, 4, 29, 30):
        ordered = sorted(f[col] for f in features)
        for f in features:
            f.append(bisect.bisect_left(ordered, f[col]) / max(len(ordered) - 1, 1))
    return eligible, features, plat_slope


def tree_value(node, features):
    while isinstance(node, list):
        feature, threshold, left, right = node
        node = left if features[feature] <= threshold else right
    return node


def ensemble_score(ensemble, features):
    total = ensemble["base"]
    for tree in ensemble["trees"]:
        total += ensemble["lr"] * tree_value(tree, features)
    return total


def rank_fraction(scores):
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    for position, index in enumerate(order):
        ranks[index] = position / max(len(scores) - 1, 1)
    return ranks


def pick_count(plat_slope):
    """How many picks this kind of week rewards (from practice snapshots).

    The score's denominator grows with every pick past the breakout count,
    so listing extra games mostly dilutes: on the practice snapshots the
    quiet weeks (2-4 breakouts) score best with about 4 picks and normal
    weeks (4-8) with about 7, not the full 5/8 the breakout counts suggest.
    """
    if plat_slope < -0.017:
        return 0  # platform drifting down hard: nothing breaks out
    if plat_slope < -0.002:
        return 4  # quiet week: 2-4 breakouts
    if plat_slope < 0.015:
        return 7  # normal week: 4-8 breakouts
    return 10  # viral week: more breakouts than picks allowed


def solve(snapshot, model):
    games = snapshot["games"]
    # The brief's tiny example: one eligible game, name it.
    eligible, features, plat_slope = snapshot_features(games)
    if not eligible:
        return []
    if len(games) <= 3:
        ranked = sorted(eligible, key=lambda g: -g["daily_visits"][-1])
        return [g["id"] for g in ranked[:1]]
    count = pick_count(plat_slope)
    if count == 0:
        return []
    label_scores = [ensemble_score(model["label"], f) for f in features]
    total_scores = [ensemble_score(model["total"], f) for f in features]
    label_ranks = rank_fraction(label_scores)
    total_ranks = rank_fraction(total_scores)
    # The label ensemble (trained on the breakout outcome itself) ranks
    # practice breakouts clearly better than the total-visits ensemble, so
    # it carries most of the weight; the total-visits rank stays as a
    # stabilizer for games whose label score is borderline.
    combined = [0.75 * a + 0.25 * b for a, b in zip(label_ranks, total_ranks)]
    order = sorted(range(len(eligible)), key=lambda i: -combined[i])
    chosen = order[:count]
    # Trim trailing picks the label ensemble rates as near-hopeless: on the
    # practice snapshots every breakout it scored below -3 was ranked far
    # outside the picks anyway, and a hopeless tail pick only dilutes the
    # score. Keep at least one pick -- an empty list scores 0 in any week
    # where something did break out.
    while len(chosen) > 1 and label_scores[chosen[-1]] < -3.0:
        chosen.pop()
    return [eligible[i]["id"] for i in chosen]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "model.json"), encoding="utf-8") as handle:
        model = json.load(handle)
    input_dir = sys.argv[1] if len(sys.argv) > 1 else "/input"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "/output"
    os.makedirs(output_dir, exist_ok=True)
    for name in sorted(os.listdir(input_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(input_dir, name), encoding="utf-8") as handle:
            snapshot = json.load(handle)
        answer = {"ranked": solve(snapshot, model)}
        out_name = name[: -len(".in")] + ".out"
        with open(os.path.join(output_dir, out_name), "w", encoding="utf-8") as handle:
            handle.write(json.dumps(answer) + "\n")


if __name__ == "__main__":
    main()
