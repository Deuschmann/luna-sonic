# Early branch probe

## Research workflow update (2026-12-01)

Use each result to determine the next experiment. If a metric saturates or a
comparison cannot distinguish the hypothesis, change the state distribution,
measurement or baseline and continue. Preserve the negative result and the reason
for the change. Separate discovery from new-trajectory validation; do not select
validation examples by a method's improvement. Finish with evidence that supports
or rejects a concrete mechanism and a prioritized next direction.

The first completed loop is [controlled state changes and candidate renewal](results/20261201/RESULTS.md).
Its main result is that incorporating fresh state information into candidate
generation matters more than deeper ranking of a stale candidate pool in these
tests. See [protocol](IMPULSE_PROTOCOL.md) for discovery and validation boundaries.
The [flow geometry audit](results/20261201/GEOMETRY_AUDIT.md) explains the
old-anchor mixture loss and checks whether pre-outcome flow signals identify
stale candidate pools.
An independently seeded [holdout test](results/20261201/GEOMETRY_HOLDOUT_RESULTS.md)
shows that the explored one-call geometry threshold does not transfer.
The [flow-state reuse boundary report](results/20261201/FLOW_REUSE_RESULTS.md)
tests one-call early pruning, tight remaining budgets, immutable asynchronous
prefixes, a targeted grasp task, and a no-simulator candidate scorer.
The [action-dimension correction](results/20261201/ACTION_DIM_CORRECTION_RESULTS.md)
is the canonical result for that scorer and the later catcher/catapult contact tests;
the earlier scorer omitted active control channels in two tasks.

This experiment uses the official frozen RTC imitation policies. It does not call
the Luna API, change SONIC, train a model, or implement the proposed full algorithm.

## Reproduce

From the repository root:

```bash
git submodule update --init
uv sync --frozen --python 3.11
mkdir -p assets/bc/31/policies
for level in grasp_easy hard_lunar_lander catcher_v3 catapult; do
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

On the current server, system cuDNN 9.10.2 is available as `libcudnn.so.9`.
The initial run installed the upstream lock with `uv sync --frozen
--no-install-package nvidia-cudnn-cu12`, then used this system library instead of
the lock's cuDNN 9.7.0.66 wheel. JAX GPU initialization and matrix multiplication
were checked successfully on one RTX 5060 Ti. This dependency deviation is recorded
here and in the GPU result metadata; the original lock file is unchanged.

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
  All reported timing methods include random-noise generation.
  All use JAX `highest` matrix multiplication precision (FP32). The first GPU
  attempt with default precision showed a 0.000713 maximum action discrepancy
  when shrinking batch size; it failed the equivalence assertion. We changed
  precision rather than loosening the assertion. These FP32 timings must not be
  compared directly to published BF16/TF32 timings.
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

## Completed first run (2026-11-30)

See [results and interpretation](results/20261130/RESULTS.md).
The completed physics/selection run used CPU; GPU measurements were run separately
on its saved observations with `gpu_timing.py`. A combined GPU physics/render probe
ended with SIGTERM before producing results, so it is not reported as completed.

```bash
JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  .venv/bin/python experiments/early_branch_probe.py --states 16 --output probe_output/cpu_initial
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  .venv/bin/python experiments/gpu_timing.py
```

Archived CPU output was generated from initial commit `4594c11`, before the explicit
FP32 setting and noise-inclusive pruning timer were added. Its CPU pruning timing
excludes noise generation and must not be used for the final latency comparison.
The final comparison uses only `gpu_timing.json`, whose methods all include noise.
In the original CPU `summary.json`, `upstream_commit` names the then-current code
commit, not the pristine upstream base; the base is
`9296f31d62d5bfeb5779dcb2f9bcf71ca37f448b`. Later code corrects this field name.
