# Rejected H100 MegaMoE Candidates

This is a record of attempts that were useful to try, but did not become the default large-M route.

## Cheap Knobs

| candidate | result | note |
|---|---|---|
| `DG_SM90_MOE_FORCE_BLOCK_M=128` | regression | 2048 rose to about 2104 us vs 1533 us DeepEP |
| `DG_SM90_MOE_L2_NMAJOR=1` | no material gain | 2048 about 1776 us vs 1540 us DeepEP |
| `DG_SM90_MOE_DIRECT_L2_SCATTER=1` | regression | 2048 about 2135 us vs 1504 us DeepEP |
| `DG_SM90_MOE_ONE_WARP_CLEANUP=1` | no material gain | 2048 about 1759 us vs 1515 us DeepEP |
| `DG_SM90_MOE_ASYNC_L1_STORE=1` | no material gain | 2048 about 1751 us vs 1511 us DeepEP |

## Structural Probes

| candidate | result | note |
|---|---|---|
| skip combine barrier | correct on sampled cases, still slow | 2048 about 1737 us, 4096 about 3154 us, 8192 about 6241 us |
| L2 dual accum | downgraded | small improvement only; not enough to close the large-M gap |
| L2 BN128 | regression | 2048 about 2039 us |
| split SFA TMA | regression | 2048 about 1862 us |
| more dispatch warps | rejected | 4 warps about 1886 us; 8 warps hit a register-budget assert |
| single kernel route | regression | 2048 about 1820 us |
| large_m_grouped | replay-only EPW32 structure candidate | do not fold into current_auto; use only for large-M structural experiments |
| large_m_grouped_epw16 | retained structural candidate | intermediate L1 expert-wave width; benchmark before using as a fused fallback |
| large_m_grouped_dense | replay-only dense-dispatch variant | only compare after route-to-route correctness passes |

## Green Context Experiments

| candidate | result | note |
|---|---|---|
| direct green split | rejected | 128 correctness failed; large-M remained slower than DeepEP |
| unsafe serialized green split | rejected | correctness failed |
| K123 skeleton | kept for correctness | correct, but not a performance win |
| K123 Green overlap | kept as experiment only | correct, but slower than the current fused route |

## Route Sweep

| tokens/rank | best SM90 label | best SM90 us | best DeepEP us | recommendation |
|---:|---|---:|---:|---|
| 128 | pr352_like_no_auto | 555.0 | 1427.0 | pr352_like_no_auto |
| 256 | current_auto | 570.0 | 1025.0 | current_auto |
| 512 | current_auto | 599.0 | 815.0 | current_auto |
| 2048 | current_auto | 1738.0 | 1588.0 | deepep |
| 4096 | current_auto | 3177.0 | 2851.0 | deepep |
| 8192 | current_auto | 5870.0 | 5296.0 | deepep |
