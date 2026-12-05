# undervisited-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Forecasts which games under 25,000 visits will pass 100,000 visits within
30 days, from one snapshot of game records (14 days of daily visits,
favorites, session length, age).

## How it works

- **Robust growth fits.** Each game's daily counts get an outlier-downweighted
  log-linear fit (full window, last 7 days, last 5 days), so a one-day spike
  that fades is not mistaken for sustained growth. Fitted levels, window
  medians, spike ratios, favorites share, session length, age and several
  decaying-growth projections of the next 30 days become features.
- **Week detection.** The established games (25k+ visits) reveal the
  platform's drift: viral weeks drift up, dead weeks drift clearly down.
  That sets the number of picks — 10, 7, 4, or an empty list when nothing
  is going to break out. Fewer picks than the breakout count, because the
  score's denominator grows with every extra pick and dilutes the hits.
- **Two boosted-tree ensembles** (`model.json`, fitted weights as data):
  one trained on the breakout label, one on log total visits after 30 days,
  both fitted on the 12 public practice snapshots from the competition kit.
  The ranking weights their within-snapshot ranks 3:1 toward the label
  ensemble, and trims trailing picks it rates as near-hopeless.

`main.py` reads `/input/<id>.in` and writes `/output/<id>.out` as
`{"ranked": [...]}`. Pure Python 3 standard library, deterministic.
