# Matched-state pruning diagnosis

Run after the original CPU probe, from the repository root:

```bash
JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  .venv/bin/python experiments/diagnose_pruning.py
```

This uses saved candidates and observations, not a fresh set of easy examples.
The original visited states are recovered by replaying the saved executed actions;
the recovered observations must match the saved observations. Original exact-physics
regrets at NFE 1/2/5 must also match the previous run. Terminal states are frozen.

The following components are separated:

| Comparison | Question | Limitation |
|---|---|---|
| Early action estimate vs final actions at NFE 1..5 | Does denoising still change the action's direction or magnitude? | Not a test of learned dynamics |
| Raw continuity vs effective-action continuity | Do unused or clipped action coordinates distract the score? | Continuity still does not define task success |
| Exact simulator applied to early vs final actions | Does early ranking fail even with exact dynamics? | Early action uncertainty remains |
| Oracle magnitude correction then exact simulator | Can correcting only the raw action-vector norm rescue ranking? | Uses unavailable final norms; diagnostic only, not a method |
| Exact best candidate vs within 5% of candidate score range | Does exact-identity accuracy exaggerate a small score loss? | 5% threshold is descriptive, not a safety tolerance |
| Final 8-step score winner vs subsequent task outcome | Is the short-term score a useful task-value proxy? | Outcomes depend on the follow-up policy, time horizon, and sampled noise |

The short score is unchanged: `-1000 * reward + distance`. Effective actions clip
motors to [-1, 1], thrusters to [0, 1], and mask unused bindings, inactive motors,
fixed joints and automatic motors. This mask is a diagnostic for these fixed levels,
not a general contact-aware actuator influence model.

For each of the 8 fully denoised candidate chunks, execute the full first 8 actions,
then use the same frozen policy with execution horizon 4 for 56 more steps. Two
continuation-noise seeds are used. At each follow-up decision, every candidate gets
the same noise realization but its own state observation. Thus differences in
random seeds do not arbitrarily favor one branch. Success means the environment's
positive terminal reward within 64 total steps; failure is negative terminal reward.
Unfinished rollouts count as no success within this horizon, not as proven failure.

This is a value-proxy diagnostic, not a full asynchronous closed-loop comparison:
the branch choice is evaluated once from each saved state. States remain correlated.
The best observed continuation in the candidate pool is a sample oracle with
selection bias; it is not an estimate of an optimal policy's true success probability.
No learned world model is trained, so its accuracy and inference cost remain untested.

Completed results: [2026-11-30 diagnosis](results/20261130/diagnosis/RESULTS.md).
The follow-up plotting fix also restricts the original probe's displayed action
dimension to active actuator bindings. Archived original plots are retained and
annotated in their report rather than silently replaced.
