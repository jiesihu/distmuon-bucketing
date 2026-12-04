# Full result tables

## Device measurements

The [README](../README.md#5-measured-results-8-devices) contains all twelve current
paired measurements. [measured.csv](../results/measured.csv) additionally records
step ranges, native theoretical scores, NS kernel summaries, memory and hash counts.
The full-model tables below use a different evidence type: dependency simulation.

## Complete Kimi-K3 layout simulations

93 layers, full matrix widths, NS5. Seconds are historical-kernel dependency
estimates with zero network, packing and update time. DP replicas operate in
parallel; their times are not added.

| Routed experts | World | DP replicas × FSDP | EP / E-FSDP | Buckets per replica | Baseline → policy (s) | Reduction |
|---:|---:|---|---|---|---|---:|
| 896 | 32 | 1 × 32 | 32 / 1 | 93 → 14 | 45.696 → 45.488 | 0.45% |
| 896 | 128 | 1 × 128 | 128 / 1 | 93 → 1 | 11.629 → 11.422 | 1.78% |
| 896 | 256 | 1 × 256 | 128 / 2 | 93 → 1 | 6.745 → 6.394 | 5.20% |
| 896 | 512 | 1 × 512 | 128 / 4 | 93 → 1 | 3.513 → 3.197 | 8.99% |
| 896 | 1024 | 1 × 1024 | 128 / 8 | 93 → 27 | 3.413 → 1.632 | 52.19% |
| 896 | 1024 | 1 × 1024 | 64 / 16 | 93 → 27 | 3.413 → 1.632 | 52.19% |
| 896 | 1024 | 2 × 512 | 128 / 4 | 93 → 1 | 3.513 → 3.197 | 8.99% |
| 112 | 32 | 1 × 32 | 8 / 4 | 93 → 14 | 7.3366 → 6.5066 | 11.31% |
| 112 | 128 | 4 × 32 | 4 / 8 | 93 → 14 | 7.3366 → 6.5451 | 10.79% |

With 896 experts at world128, each rank has seven complete local experts.
At world256/512, each EP partition's seven experts are stored as 4/3 or 2/2/2/1
across E-FSDP ranks, still allowing Local NS. At world1024/E-FSDP8 or 16,
sharding enters matrix rows and NS requires redistribution.

### Phase-level effect at 1024 ranks

| Layout | Ordinary buckets | Expert buckets | Simulated time (s) |
|---|---:|---:|---:|
| Original | 47 | 46 | 3.413232 |
| Merge ordinary buckets only | 1 | 46 | 1.631906 |
| Complete policy | 1 | 26 | 1.631906 |

The busiest rank's cumulative theoretical compute decreases by only 0.008%.
Tasks previously gated by successive bucket dependencies execute concurrently
across more ranks. This is why pipeline time can change much more than cumulative
rank compute.

## Full DeepSeek and Qwen simulations

DeepSeek-V4 Flash: 43 layers, 256 routed experts. Qwen3-235B-A22B: 94 layers,
128 experts. DeepSeek-V4.1 Flash text model: 40 layers, 384 experts. EP128 in
all rows. Times are milliseconds, with the same zero-network model.

| Model | World | DP replicas × FSDP | E-FSDP | Buckets per replica | Baseline → policy (ms) | Reduction |
|---|---:|---|---:|---|---|---:|
| DeepSeek-V4 | 256 | 1 × 256 | 2 | 45 → 1 | 693.69 → 664.63 | 4.19% |
| DeepSeek-V4 | 512 | 1 × 512 | 4 | 45 → 14 | 629.59 → 348.88 | 44.59% |
| DeepSeek-V4 | 1024 | 1 × 1024 | 8 | 45 → 18 | 619.60 → 190.82 | 69.20% |
| Qwen3-235B-A22B | 256 | 1 × 256 | 2 | 96 → 30 | 761.28 → 181.26 | 76.19% |
| Qwen3-235B-A22B | 512 | 1 × 512 | 4 | 96 → 37 | 759.04 → 99.01 | 86.96% |
| Qwen3-235B-A22B | 1024 | 1 × 1024 | 8 | 96 → 25 | 759.04 → 58.05 | 92.35% |
| DeepSeek-V4.1 | 256 | 1 × 256 | 2 | 40 → 1 | 2459.25 → 2266.11 | 7.85% |
| DeepSeek-V4.1 | 512 | 2 × 256 | 2 | 40 → 1 | 2459.25 → 2266.11 | 7.85% |
| DeepSeek-V4.1 | 1024 | 4 × 256 | 2 | 40 → 1 | 2459.25 → 2266.11 | 7.85% |

DeepSeek timing coverage is approximately 100% by cost; Qwen exact-shape
coverage is only 3.60%, with most timing extrapolated from nearby shapes.
Qwen's baseline is an external Muon experiment recipe.

V4.1 FSDP512/1024 was rejected by native sharding because the shared w13 row
dimension (2304) is not divisible. The table instead uses verified DP2/4 ×
FSDP256 layouts. Those rows have the same per-replica work and are not a
strong-scaling comparison.

DeepSeek-V4's baseline has 22 ordinary buckets containing an indivisible
attention.wo_b NS task of approximately 27.94 ms. Their peak sum is 614.79 ms.
Adding ranks does not split that NS matrix; the original phase structure remains
a bottleneck. More work can execute in parallel after regrouping.

## Communication and temporary memory

Remote bytes sum input and return across ranks. Temporary memory is a
geometry-based maximum-rank estimate, including transport buffers, reusable
processing scratch and NS intermediates, not complete-training peak allocation.

| Kimi layout | Remote GiB: baseline → policy | Temporary GiB: baseline → policy |
|---|---|---|
| 896 experts, world128, EP128/EFS1 | 150.148 → 195.464 | 2.54 → 3.59 |
| 896 experts, world256, EP128/EFS2 | 170.371 → 199.820 | 2.26 → 2.55 |
| 896 experts, world512, EP128/EFS4 | 183.713 → 201.624 | 2.08 → 2.18 |
| 896 experts, world1024, EP128/EFS8 | 9067.595 → 9075.878 | 2.09 → 2.68 |
| 896 experts, world1024, EP64/EFS16 | 9701.533 → 9709.815 | 2.09 → 2.68 |
| 112 experts, world32, EP8/EFS4 | 94.9046 → 94.9215 | 3.3796 → 11.8350 |

For n same-size matrices received by one compute rank, a simplified single-slot
temporary breakdown is nM packed reception + M reusable reconstruction scratch
+ W NS intermediates. A storage rank sending n local shards of M/P uses nM/P
packed storage-side space plus M/P reusable preparation scratch. Real ranks can
have both roles, and the runtime has two transport slots; sum simultaneously
live allocations rather than multiplying every reusable workspace by n.

Training peak is the maximum over time of persistent state and all live
temporary allocations, including forward/backward activation/FSDP allocations.
Whether transport buffers persist outside the optimizer affects this peak.

## What the results suggest

- Cross-layer membership helps when indivisible large matrices leave ranks idle
  within early phases.
- Local work dominating an already balanced layout leaves little movable work.
- Cumulative FLOP balance and dependency-aware completion time measure different
  things; the policy score is only a proxy.
- Communication growth and first-bucket offload prefetch can offset compute gains.
- Multi-node measurements and paired full-step/offload validation remain open.
