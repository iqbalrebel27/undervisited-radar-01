# Ensemble Radar v3

An original forecaster for the make.fun bounty **"Undervisited Radar:
Rank the Next Roblox Breakout"**. It reads one snapshot of Roblox game
records and ranks the eligible games (under 25,000 total visits) most
likely to pass 100,000 visits within the next 30 days.

## Method

Daily visits are despiked (days above 2.5x the median nonzero day are
capped at it), 21 robust features are computed, and the breakout score
is the v2 ensemble, kept intact:

- a logistic regression on the 21 features;
- a gradient-boosted tree classifier;
- a gradient-boosted regression on log future visits, read as a
  100,000-line crossing probability via the normal CDF.

On top of that base, v3 changes how the shortlist is decided:

- **Soft week-kind posterior.** Instead of v2's hard thresholds on the
  median log level-ratio of established games, kind-conditional
  Gaussians (none / quiet / normal / viral) plus the published final
  composition as prior give a posterior over the breakout count |T|.
- **Expected-pass list length.** Probabilities are moment-matched so
  they sum to E|T|, and the list length k (0-10) is chosen to maximise
  the exact expected pass probability over the |T| posterior and the
  final's 0.2 / 0.4 / 0.6 bar mix.
- **Young-launch experts.** Games with at most 5 nonzero days get a
  sub-score from two logistic experts (full 11-feature and 6-feature
  level-only), combined by taking their max, shrunk in logit space
  toward the pooled young base rate with a Bayesian evidence factor
  nnz/(nnz+3), and merged into the main probability by noisy-OR.
- **Size discipline.** The GBM forests are pruned and every constant
  is quantised to 5 decimals, so near-ties in score are decided by the
  deterministic id tie-break rather than float noise.

## Validation

Official dev pack: **100/100**. Output is deterministic: same input,
byte-identical output; ties break by game id.

## Running

    python3 main.py input.in output.out

No arguments: reads the first `/input/*.in`, writes `/output/<id>.out`.
Answer: `{"ranked": [...]}` — at most 10 eligible ids, each once.
Stdlib only; malformed rows are skipped and an unreadable snapshot
still yields a valid (empty) answer.

## Changes from v2

Soft week-kind posterior replaces hard week thresholds; list length
maximises expected pass probability; young-launch experts added;
forests pruned, constants quantised to 5 decimals.

## License

MIT — see `LICENSE`.
