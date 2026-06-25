# H100 MegaMoE Optimization Plan

This folder is the current GLM5/H100 planning bundle:

- reusable host route policy
- benchmark plan
- rejected-candidate ledger

## Current Performance

Decision lane is `event-normal` only. Kineto, phase profile, trace profile, and SASS are attribution lanes only.

| tokens/rank | Mega `current_auto` us | DeepEP us | read |
|---:|---:|---:|---|
| 128 | 551 | 1322 | Mega faster |
| 256 | 583 | 896 | Mega faster |
| 512 | 649 | 716 | Mega slightly faster |
| 1024 | 943 | 1323 | Mega faster |
| 2048 | 1751 | 1514 | DeepEP faster |
| 4096 | 3177 | 2851 | DeepEP faster |
| 8192 | 6203 | 5403 | DeepEP faster |

Latest large-M gap:

- 2048: about +237 us against DeepEP
- 4096: about +326 us against DeepEP
- 8192: about +800 us against DeepEP

## Current Route Policy

- 128 tokens/rank: `small_m_no_auto`
- 256 / 512 / 1024: `current_auto`
- 2048 / 4096 / 8192: `deepep` fallback
- `large_m_grouped_epw16`: explicit structural large-M fused candidate when DeepEP fallback is unavailable
- `large_m_grouped` / `large_m_grouped_dense`: replay-only EPW32 large-M probes, kept outside the default ladder

That policy is encoded in `h100_megamoe_route_policy.py`.

## Large-M Sweep Entry

Use `benchmarks/h100-megamoe/run_large_m_route_sweep.sh` to rerun the decision lane:

```bash
DEEPGEMM_ROOT=/path/to/DeepGEMM_pr352 \
bash benchmarks/h100-megamoe/run_large_m_route_sweep.sh
```

The script runs 2048 / 4096 / 8192 tokens/rank, route-to-route correctness,
DeepEP baseline, and event-normal timings for `current_auto`,
`large_m_grouped_epw16`, `large_m_grouped`, and `large_m_grouped_dense`.

## Benchmark Plan

1. Keep `event-normal` as the only performance decision lane.
2. Use Kineto only to attribute `l1_math_loop`, `dispatch_pull`, and `combine_barrier`.
3. Keep the fused path on small/medium shapes.
4. For 2048/4096/8192, prefer the DeepEP fallback until a structural fused candidate beats it.
5. If we return to fused large-M work, only pursue structural changes:
   - grouped-GEMM-like large-M math loop
   - PR357-style K1/K2/K3 split with explicit readiness/ownership
   - Green Context as a separate experimental branch
6. The retained fused large-M route is an EPW sweep, not a default route:
   - `large_m_grouped_epw16`: intermediate L1 expert wave width
   - `large_m_grouped`: all-local-expert L1 wave replay
   - `large_m_grouped_dense`: all-local-expert replay with denser dispatch threads
7. Do not route large-M back to `current_auto` by default.

## Re-benchmark Trigger

Re-run the large-M lane only when a candidate changes one of:

- L1/L2 pair duration
- dispatch pull cost
- combine barrier cost
- large-M route selection
- large-M L1 experts-per-wave selection

Cheap local knobs are considered closed.
