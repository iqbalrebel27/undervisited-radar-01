# Undervisited Radar — Despiked Logistic Radar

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
2. **Score.** Every eligible game gets a breakout probability from a logistic
   regression on 10 features: growth (log ratio of the median of the last 5
   nonzero days to the first 5; 0 when fewer than 8 nonzero days on a
   14-day snapshot; k = min(5, len//2) on shorter snapshots), log level
   (median of the last 5 nonzero days), favorites ratio, average session
   length / 20, log age, a new-launch flag (age ≤ 4), log last-day visits,
   log total visits, and the interactions growth × favorites ratio and
   growth × log level. The weights are constants fitted on the 12 public
   practice snapshots (plain logistic regression, L2 λ = 5, no class
   weights) and bundled in `main.py` — no data file is read at run time.
3. **Week type.** The kind of week is inferred from the established
   (ineligible, ≥ 25,000 visits) games: the median log level-ratio
   (median of the last 5 days / median of the first 5) across them.
   Below −0.15 → a nothing-week, answer `[]`; below −0.05 → quiet week,
   top 3; below +0.12 → normal week, top 6; otherwise viral week, top 10.
   The list length matters because the score is nDCG-like: a list longer
   than the week's true breakout count is penalised through the denominator.
4. **Output.** The top-k games by probability, with a floor of P ≥ 0.02,
   as `{"ranked": [...]}` — at most 10 ids, each eligible, each once.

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

Dev score on the 13 public examples: **84/100** — 11 of 13 cases pass
at bar 0.4 (ex1 scores 1.0; the three nothing-weeks p10–p12 score 1.0
with the correct empty list). The two misses are the 2-breakout quiet
weeks p01 (0.296) and p02 (0.191), whose breakouts are marginal
(growth 0.58–0.88, age 3–4 launches) and not cleanly separable from
dozens of similar candidates. Leave-one-snapshot-out: 80/96 on p01–p12,
so the model generalises rather than memorising.

Variants tried and beaten: pure exponential projection (4/100), ridge
regression on log-future-visits (24/100), logit without despiking
(40/96), manual probability buckets (64/96), class-weighted logit
(72/96), growth without the 8-nonzero-day rule (64/96 LOSO).

## Running

```sh
python3 main.py            # reads /input/*.in, writes /output/<id>.out
python3 main.py in.json out.json   # explicit paths (local testing)
```

Python 3.13, standard library only. Fully deterministic — no randomness,
no network, no files read besides the input snapshot. Runs in well under
2 seconds per case (~300 games).
