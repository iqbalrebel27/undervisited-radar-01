# Undervisited Radar — Ensemble Radar v2

An original forecaster for the make.fun bounty
**"Undervisited Radar: Rank the Next Roblox Breakout"**.
It reads one snapshot of Roblox game records and ranks the eligible games
(under 25,000 total visits) most likely to pass 100,000 visits within the
next 30 days.

## How it works

1. **Despike.** Each game's daily visits are capped: any day above 2.5× the
   median nonzero day is replaced by that median. A single spike day is the
   main trap in this data — it inflates level and fake slope, then fades —
   so spikes are removed before anything is measured.
2. **Features.** 21 features per game: robust trend statistics on the
   despiked series (median-based growth over two windows — last-5/first-5
   nonzero days and last-7/first-7 means — a log-linear slope and its
   acceleration between halves, the up-day share, dispersion, the raw
   spike ratio), engagement ratios (favorites per visit, favorites per
   day, average session length), and two feasibility views of the 100,000
   line: the daily average still needed versus the current level, and the
   projected total if the recent run-rate simply holds for 30 days.
3. **Score.** The breakout probability is the average of three models,
   all fitted on the 12 public practice snapshots and bundled in
   `main.py` as constants (no data file is read at run time):
   - a logistic regression on the 21 features (L2 λ = 10);
   - a gradient-boosted tree classifier (150 depth-2 trees, exact greedy
     splits, learning rate folded into the leaf values);
   - a gradient-boosted regression on log future visits, converted to a
     probability by asking how likely a lognormal outcome with the
     training residual σ is to cross the 100,000-visit line.
   The three models disagree per week type in instructive ways; averaging
   them is what lifts the hard cases (see Validation).
4. **Week type.** The kind of week is inferred from the established
   (ineligible, ≥ 25,000 visits) games: the median log level-ratio
   (median of the last 5 days / median of the first 5) across them.
   Below −0.15 → a nothing-week, answer `[]`; below −0.05 → quiet week,
   top 3; below +0.12 → normal week, top 6; otherwise viral week, top 10.
   The list length matters because the score is nDCG-like: a list longer
   than the week's true breakout count is penalised through the denominator.
5. **Output.** The top-k games by ensemble probability as
   `{"ranked": [...]}` — at most 10 ids, each eligible, each once.
   Malformed rows (missing id, unusable visits, broken series) are
   skipped defensively rather than crashing the run.

## Why these signals

Fitted and validated on the 12 public practice snapshots (~2,300 eligible
games with known 30-day outcomes):

- Steady growers with growth ≥ 1.0 break out 16% of the time; with a
  favorites ratio ≥ 0.05 that jumps to 37% — the strongest single signal.
  Growth below 0.5 almost never breaks out (≤ 1.1%).
- New launches (age ≤ 4) with a last day ≥ 500 visits break out 6–25%
  depending on age; below 200 last-day visits they almost never do.
- One-day spikes break out only 2.1% of the time — hence the despike.
- Declining games (growth ≤ −0.35) never break out in the practice data.
- The week-type thresholds separate the four kinds cleanly on all 12
  practice snapshots (viral ≥ +0.23, normal ≈ 0.00–+0.03,
  quiet −0.10…−0.02, nothing ≈ −0.22).

## Validation (official kit checker)

Dev score on the 13 public examples: **92/100** — 12 of 13 cases pass
(v1 scored 84/100). Per case: ex1 1.0 · p01 0.469 (v1: 0.296) ·
p02 0.303 (v1: 0.191, the only miss) · p03 0.765 · p04 0.775 ·
p05 0.624 (v1: 0.494) · p06 0.546 · p07 0.511 (v1: 0.420) ·
p08 0.870 (v1: 0.782) · p09 0.718 (v1: 0.539) · p10–p12 1.0
(correct empty lists). Pooled over p01–p12 the picks' precision rises
0.50 → 0.57 and recall 0.44 → 0.50 versus v1.

Leave-one-snapshot-out (the honest generalisation estimate): the
ensemble scores 57 final-scheme points across p01–p12 versus 49 for
the v1 model refit the same way, and its ranking is stable across
boosting hyperparameters — the gain comes from model diversity, not
from a knife-edge fit. The remaining misses are the marginal
2-breakout quiet weeks, whose winners are only weakly separable from
dozens of similar candidates, plus a residue of breakouts with no
visible signal in the window at all.

Variants tried and beaten: the v1 single logit on its 10 features,
the 21-feature logit alone, either boosted model alone, rank-averaged
ensembles, snapshot-percentile features, and adaptive list lengths
driven by total predicted probability (they break the nothing-weeks,
which the week-type gate handles exactly).

### Independent re-validation (final QA pass)

The finished entry was re-checked end to end with fresh eyes: every
case of the dev pack was run twice through the kit's official checker
— **92/100, per-case scores identical to the table above, both runs
byte-identical, slowest case 0.25 s of the 2 s cap** — and the model
constants were audited (21/21/21 logit weights, means and scales;
150 + 150 trees; every split's feature and node indices in range).
The model itself was left untouched; four defensive fixes were made
in the surrounding code, none of which changes any output on
spec-shaped data (the dev scores above are post-fix):

- `growth7` divided the post-day-7 sum by 7 even for series longer
  than 14 days, overstating the recent mean; it now uses the last
  7 days, exactly as fitted.
- A JSON integer too large for a float (e.g. `visits: 10**400`)
  raised `OverflowError` out of `_num` and crashed the run; it now
  degrades to the field default.
- A game with NaN `visits` slipped past the eligibility comparison
  (every NaN comparison is false); non-finite visits are now skipped.
- An unreadable input file exited 1 without writing an answer; it
  now still writes `{"ranked": []}`, which is worth full marks on a
  nothing-week and never worse than crashing anywhere else.

`tests/run_tests.py` (standard library only, synthetic data) covers
the answer contract (≤ 10 unique eligible ids), the known ordering
on a synthetic snapshot (steady growers ahead of the one-day spiker
and the decliner), the week-type gates (nothing-week → empty list,
viral week → exactly 10 picks), a battery of junk-row edge cases
that must never crash, and byte-determinism across two runs.
All 31 checks pass.

## Running

```sh
python3 main.py            # reads /input/*.in, writes /output/<id>.out
python3 main.py in.json out.json   # explicit paths (local testing)
python3 tests/run_tests.py # self-contained edge-case + ordering tests
```

Python 3.13, standard library only. Fully deterministic — no randomness,
no network, no files read besides the input snapshot. Runs in well under
2 seconds per case (~300 games; measured ≤ 0.23 s including interpreter
start).
