# Early branch probe

This experiment uses the official frozen RTC imitation policies. It does not call
the Luna API, change SONIC, train a model, or implement the proposed full algorithm.

## Reproduce

From the repository root:

```bash
git submodule update --init
uv sync --frozen --python 3.11
mkdir -p assets/bc/31/policies
for level in grasp_easy hard_lunar_lander; do
  curl -fL --connect-timeout 15 --max-time 180 --retry 3 \
    "https://storage.googleapis.com/rtc-assets/bc/31/policies/worlds_l_${level}.pkl" \
    -o "assets/bc/31/policies/worlds_l_${level}.pkl"
done
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=disabled \
  .venv/bin/python experiments/early_branch_probe.py --states 16
```

`--levels grasp_easy --states 2 --output probe_output/smoke` is a smaller smoke run.
Use `JAX_PLATFORMS=cpu` for a CPU diagnostic; CPU timings must not be reported as GPU timings.
Downloaded weights, the virtual environment, and generated outputs are ignored by Git.
Source code, protocol, and the final small result summary are version controlled.

## Protocol

- Official final epoch (31) checkpoints; 5 Euler steps, chunk length 8, 8 noise seeds
  per observation. Checkpoint hashes and source/script versions are saved.
- A trajectory visits 16 states per level, executing four actions between observations.
  These are correlated states, not 16 independent trials. A terminal episode resets.
- One-step endpoint estimates use the velocity computed at NFE 1, 2, and 5, at
  flow times 0, 0.2, and 0.8. The estimate costs no extra network evaluation.
- Every candidate is denoised fully for the reference comparison. The instrumented
  sampler is checked against the upstream `FlowPolicy.action` using identical noise.
- Continuity scoring is the upstream backward-only BID objective with delay 0 and
  prefix horizon 4. We measure retention of the final continuity winner by the early
  top 1/2 candidates, regret, action RMSE and pairwise-distance rank correlation.
- Real N-to-1 pruning after NFE 1/2 is timed and checked against the corresponding
  fully denoised branch. The benchmark includes 5 warm-ups and 30 synchronized calls.
- Physics rollouts compare actual task-object displacement. An additional oracle
  score uses reward and distance from deterministic simulator rollouts. This is
  diagnostic ground truth, NOT a cheap deployable verifier. Terminal states freeze.
- All candidates from a given observation share the exact same initial physical
  state. There is no execution noise in the diagnostic (unlike the original paper's
  noisy-action evaluation), no injected event, and no asynchronous simulation.

## Outputs and interpretation

`probe_output/initial/` contains per-level JSON, raw NPZ arrays, an overview PNG,
a visited-state rollout GIF and an eight-panel candidate execution GIF. The overview
shows the state with maximum candidate endpoint spread among the sampled states;
it is explicitly selected for visibility, not representative success-rate evidence.

The plots show one varying action dimension and the green task-object centroid in
world coordinates. Neither proves left/right obstacle-avoidance modes. Task modes
and feasibility need explicit labels in a suitable environment. Near-identical
oracle scores also make a uniquely named best branch meaningless; report regret
and score spread rather than arbitrary tie-breaking success.

Timing covers only the action model and specified selection, not a VLM, new image
encoding, physics, or transport. `bid_backward_only` is not full BID with its weak
policy/forward contrastive score. RTC timing uses delay 0 and prefix 4 solely as
a cost comparison. These timings do not constitute a matched closed-loop benchmark.

Next gate: establish genuine alternative feasible modes; then introduce a controlled
event at different times relative to pruning and measure retention of a feasible
post-event branch. Do not claim dynamic responsiveness from this initial probe.
