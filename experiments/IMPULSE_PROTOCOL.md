# Adaptive research loop: controlled physical changes (2026-12-01)

Previous evidence: 510/512 candidate continuations succeeded on ordinary states;
therefore exact-best identity accuracy did not test the intended failure mode.
This experiment changes the state distribution, then adapts the next comparison
based on candidate coverage rather than stopping at an inconclusive normal-state test.

## Discovery and validation separation

1. Discovery: use saved lunar-lander states 0,4,8,12; inject horizontal velocity
   changes -4,-2,-1,-0.5,0,0.5,1,2,4 m/s into movable green task bodies. Test all
   eight saved candidates with one shared continuation seed. Report the full grid,
   including all-success and no-success pools, without filtering them from results.
2. Choose at most one negative and one positive nonzero impulse with the largest
   number of states containing both successful and unsuccessful candidates; break
   ties in favor of the smaller absolute impulse. If a sign has no mixed states,
   skip that sign rather than select an impulse by a method's measured improvement.
3. Validation: generate new normal-state trajectories using policy/noise seeds
   20261201,20261202,20261203, sample indices 0,4,8,12, and test the chosen impulses
   plus zero impulse. Use two matched continuation seeds. The trajectory is the
   cluster, not each branch an independent experiment. This is small-scale evidence.
4. Compare old-observation candidates, fresh-observation restart, and switching the
   condition after two velocity evaluations while retaining the current flow state.
   All receive the same initial noise and perturbed physical state. Fresh restart
   requires five new evaluations after feedback; condition refresh requires three.
   Their total pre-feedback work is not ignored when discussing compute.

Before validation, add an equal-post-feedback-budget baseline: restart from noise
with the new observation using only three Euler steps (`fresh3`). Refresh likewise
uses three remaining velocity evaluations. Both have two sunk pre-feedback calls;
the five-step fresh restart has two additional calls. Without this baseline,
refresh-vs-restart differences would conflate conditioning history with step count.
Zero-impulse `fresh3` need not equal the five-step baseline. Bit-identical action
pools reuse the same deterministic continuation result, with this reuse recorded.

Selection comparisons include raw/active continuity, exact-physics scoring at early
and final stages, early retain-two then final scoring, and late-feedback selection
from two branches kept before the event. The diversity heuristic retains the best
early continuity candidate and its farthest effective-action candidate. It does not
use hidden future outcomes. Best-in-pool outcome is a retrospective sample oracle,
not a deployable selector or an unbiased success-probability estimate.

## What will update the next experiment

- If candidates differ in task outcomes, measure selected success and lost viable
  candidates rather than exact score-winner identity.
- If all old candidates fail but fresh candidates succeed, test conditioning refresh
  before refining selection: pruning alone cannot recover a missing action.
- If the pool covers success but exact short-horizon scoring misses it, change the
  scoring horizon or terminal value before fitting an approximate dynamics model.
- If a proposed change helps only discovery, narrow or reject that claim. Retain
  every validation case and report no-event behavior as well as event behavior.

This is exact deterministic Kinetix physics. The event occurs after an old
observation but before any of the next chunk is committed; the irreducible physical
prefix is zero. It isolates stale observations, pool coverage, and selection; it is
not a wall-clock asynchronous implementation, visual-encoder benchmark, learned
world-model evaluation, or a claim of a novel algorithm.

For each candidate: execute its eight actions, then follow the same frozen policy
for 56 further steps, with matched noise across candidates/pools/impulse values.
Track success, negative terminal reward, unfinished outcomes and terminal time
separately. Actual completion time and inference latency are different quantities.

## Evidence-driven follow-up: value horizon

Discovery showed full-action, exact-physics 8-step scoring succeeding in only 5/11
mixed pools. This cannot be blamed entirely on early denoising. Compare forecast
horizons 8,16,32 with a continuation-noise seed independent of the actual outcomes.
Choose the shortest horizon attaining the highest discovery event-case success
for full-action scoring, then check that horizon on validation, also scoring the
early-NFE2 estimates. Two independent forecast seeds are used in validation.

Audit terminal semantics: `engine_step` aggregates physics-substep rewards by max,
so a terminal can have zero reward. Report all non-success terminals separately
from unfinished outcomes. Alongside the unchanged reward/distance score, compare
`1000 * (ended and not success) - 1000 * success + distance`. This is a diagnostic
correction, not a fitted method. Record finite-state checks during forecasts.

```bash
JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  .venv/bin/python experiments/impulse_probe.py
```

After selecting -2 and +2 by the discovery rule:

```bash
JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  .venv/bin/python experiments/impulse_probe.py \
  --trajectory-seeds 20261201 20261202 20261203 --impulses -2 0 2 \
  --pools old fresh refresh fresh3 --continuation-seeds 2 \
  --output probe_output/impulse_validation
```

`impulse_horizon.py` evaluates the old candidate pool with independent forecast
noise. Discovery uses horizons 8/16/32 and one forecast seed. Validation uses 8/32
and two forecast seeds; archived `horizon_input_<seed>.json` partitions contain all
cases from each planned trajectory and were split only for scheduling.

`first_feedback_probe.py` is a later exploratory mechanism check: compare selection
after exactly one velocity evaluation under the new observation, using the saved
validation outcomes. No thresholds are fitted, but it is not a new holdout dataset.
The branch-mixture audit in `summarize_impulses.py` is also exploratory: replace
0/1/2/4/8 fresh3 candidates by old candidates chosen through pre-event active-action
continuity. It does not use actual outcome labels to choose retained branches.

`feedback_timing.py` times the expert only on one GPU. Its early-pruning measurement
uses precomputed scores; it excludes world-model scoring, feature encoding, and
inter-module synchronization. `render_impulse_example.py` replays a disclosed case
and checks its outcomes against the stored validation table.

Completed findings: [2026-12-01 report](results/20261201/RESULTS.md).
