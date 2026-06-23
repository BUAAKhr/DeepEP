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

That policy is encoded in `h100_megamoe_route_policy.py`.

## Benchmark Plan

1. Keep `event-normal` as the only performance decision lane.
2. Use Kineto only to attribute `l1_math_loop`, `dispatch_pull`, and `combine_barrier`.
3. Keep the fused path on small/medium shapes.
4. For 2048/4096/8192, prefer the DeepEP fallback until a structural fused candidate beats it.
5. If we return to fused large-M work, only pursue structural changes:
   - grouped-GEMM-like large-M math loop
   - PR357-style K1/K2/K3 split with explicit readiness/ownership
   - Green Context as a separate experimental branch

## Re-benchmark Trigger

Re-run the large-M lane only when a candidate changes one of:

- L1/L2 pair duration
- dispatch pull cost
- combine barrier cost
- large-M route selection

Cheap local knobs are considered closed.
