# Automatic DistMuon Bucketing

**An experimental, device-agnostic bucket-composition policy for distributed Muon.**

**License:** [Noncommercial use; no redistribution without written permission](LICENSE).

The bucket recipe determines which Newton–Schulz (NS) tasks are available to the
within-bucket placement planner. This project explores automatic recipes that
expose more useful parallel work while keeping the existing NS matrix boundaries,
Local execution ranks, and communication groups.

The core is small: **first-fit packing with a greedy rank-load estimate, followed
by communication-weighted placement of Local work**. TorchTitan/FlexShard still
determines the final compute owners and executes its original pipeline.

On 8 Ascend 910B3 devices, the tested reduced-depth Kimi-K3 configurations reduced
Muon optimizer time by **12.37–15.78%**. Results vary by configuration: DeepSeek
was nearly unchanged, and one Qwen configuration regressed. This repository
publishes the policy, examples, captured plans, and measurements for discussion.

## Why bucket composition matters

The baseline Kimi recipe puts the first layer's large dense FFN matrices in their
own bucket. Only a few ranks can execute those indivisible NS tasks; other ranks
have little work in that phase. Later layers have work that could fill those ranks,
but their tasks are in later buckets.

![Layer-oriented recipe versus cross-layer bucket composition](docs/images/composition.svg)

A larger task pool lets the existing placement planner assign other work alongside
the large matrices. It does not make the largest matrix cheaper. The opportunity
is to reduce idle slots and dependencies between phases.

This distinction also explains why these two quantities differ:

- **Cumulative load:** the total NS work assigned to the busiest rank.
- **Pipeline completion:** when the last dependent operation finishes.

Well-balanced cumulative work can still have slow phases if different ranks
become the bottleneck in successive buckets.

## Quick start

Python 3.10 or later; the core and examples have no third-party dependencies.

```bash
git clone https://github.com/jiesihu/distmuon-bucketing.git
cd distmuon-bucketing
python -m examples.toy
python -m examples.replay
python -m unittest discover -s tests -v
```

The toy prints every trial placement. The replay verifies Local assignment and
candidate selection against captured Kimi/DeepSeek native plans. These commands
run on CPU and do not initialize an accelerator.

The publication includes a reusable policy core and captured-plan replay, not an
end-to-end training launcher. See [integration and reproduction](docs/INTEGRATION.md)
for the backend contract and measurement protocol.

## 1. Two levels of greedy planning

![Outer first-fit placement and inner greedy rank-load estimate](docs/images/two-level-greedy.svg)

**Outer level — choose a bucket.** Sort whole named parameters by their largest
legal NS task, descending. Try each existing bucket in order, starting at bucket
0. If none accepts the parameter, create a new bucket.

**Inner level — estimate the trial bucket's peak.** Sort its legal NS tasks by
cost, descending, and repeatedly assign the next task to the least-loaded rank.
This is a lightweight longest-processing-time (LPT) estimate. The estimated
owners are discarded; only bucket membership is retained.

A named parameter stays in one bucket. It can contain multiple legal NS tasks,
so five named parameters can provide work for more than five ranks. The policy
does not invent new matrix splits.

### Capacity threshold

For one compatible redistribution domain with $P$ ranks and a reference count
$K$, let $c_j$ be the costs of its legal NS tasks:

$$
A = \left\lceil\frac{\sum_j c_j}{P K}\right\rceil.
$$

$A$ is fixed throughout this candidate. For the current parameter position $t$
and trial bucket $b$:

$$
C_{b,t}=\max\left(A,\ U_t,\ H_b\right).
$$

| Term | Meaning |
|---|---|
| $U_t$ | Largest standalone greedy rank peak among the current and remaining parameters |
| $H_b$ | Greedy peak of the bucket **before** this trial; zero for a new bucket |
| Trial peak | Peak after adding the parameter and rerunning the small LPT estimate |

Accept if the trial peak is at most $C_{b,t}$. The trial peak is never used to
raise its own threshold.

The $H_b$ term keeps an accepted large-task bucket open for smaller work that
fills idle ranks without raising its peak. First-fit revisits earlier buckets
instead of permanently closing them when a larger task fails to fit.

### Worked example: two ranks

Costs: `100, 90, 80, 70, 60, 50, 20, 10`; reference $K=3$; fixed $A=80$.
Each item is one named parameter with one legal NS task.

![First-fit backfill example with per-rank loads](docs/images/backfill.svg)

| Trial | Estimated rank loads | Capacity | Decision |
|---|---|---:|---|
| R1=100 into B0 | [100, 0] | 100 | Accept |
| R2=90 into B0 | [100, 90] | 100 | Accept |
| R3=80 into B0 | [100, 170] | 100 | Reject; start B1 |
| R4=70 into B1 | [80, 70] | 80 | Accept after B0 rejects |
| R5=60 into B2 | [60, 0] | 80 | Accept after B0/B1 reject |
| R6=50 into B2 | [60, 50] | 80 | Accept after B0/B1 reject |
| R7=20 into B2 | [60, 70] | 80 | Accept after B0/B1 reject |
| R8=10 into B0 | [100, 100] | 100 | Backfill the earlier bucket |

The final R-only buckets are `[100,100]`, `[80,70]`, and `[60,70]`.
This is the output of the published helper, not a manually chosen assignment.

## 2. Place Local work without moving its shards

Local means the stored shard already contains the complete NS computation units
it needs. This can describe expert **or non-expert** parameters.

A Local parameter is represented by a fixed-rank cost vector, such as
`[40,0]`. Moving it between buckets changes when it executes, not where its
shards are stored or computed.

![Communication-weighted Local quotas with complementary rank vectors](docs/images/local.svg)

From the R-only native plans, take a frozen communication weight:

$$
V_b=\max_r\left(\mathrm{inputSendBytes}_{b,r},
                 \mathrm{inputReceiveBytes}_{b,r}\right).
$$

For Local parameter vectors $l_{p,r}$, define:

$$
T=\max_r\sum_p l_{p,r},\qquad Q_b=T\frac{V_b}{\sum_j V_j}.
$$

Sort Local parameters by their maximum rank cost, descending. For each bucket,
compute the increase in its Local peak's quota excess:

$$
\Delta_b=\left[\max_r(L_{b,r}+l_{p,r})-Q_b\right]_+
          -\left[\max_r L_{b,r}-Q_b\right]_+.
$$

Choose the smallest $\Delta_b$, then the lowest bucket index. Here
$[x]_+=\max(0,x)$. The implementation uses integer numerators to preserve ties.

For example, `[40,0] + [0,40] = [40,40]`: the peak remains 40.
Counting the two parameter peaks separately would incorrectly charge 80.

Local placement has no FlexShard callback or simulated-time tie-breaker.
Reference bytes are frozen once, even if final native placement changes the
communication volume. If all communication weights are zero, stable ordering
chooses the first bucket; a fully Local model is represented by one Local bucket
in the experiment adapter.

## 3. Candidates, communication domains, and final selection

For a model with $N$ layers, the reference counts are:

$$
K_{base}\in\{2N,\ N,\ \lceil2N/3\rceil,\ \lceil N/2\rceil\}.
$$

The count sets the average capacity; it is **not a required number of nonempty
buckets**. No extra search over 1, 2, or 3 is appended, although packing can
naturally produce that many physical buckets.

The current adapter handles one or two redistribution domains:

1. With two domains, use $\lceil K_{base}/2\rceil$ as each domain's reference
   count, using that domain's actual rank count.
2. Pack domains separately and interleave their nonempty buckets in stable order.
   Layer, dense, and expert labels do not restrict membership within a domain.
3. Add Local work using the byte-weighted rule above.
4. Replan the complete sequence with native FlexShard, preserving its cumulative
   load tie-breaks, and obtain final per-rank costs.

The candidate score is the busiest rank's **cumulative** compute cost:

$$
S=\max_r\sum_b\left(F^{Local}_{b,r}+F^{Redistributed}_{b,r}\right).
$$

Choose the smallest $S$, then fewer physical buckets, then the smaller reference
count. Incompatible redistribution groups never share an actual communication
bucket. Backend validation must also check that each Local attachment is legal.

The cost unit is geometry-based. For a batch of $q$ matrices, NS iterations
$n$, and sorted matrix dimensions $s\le l$, the internal proxy is
$q n s^2(2l+s)$. Reported theoretical FLOPs use twice this proxy.
No device throughput, bandwidth, latency, or measured kernel time enters the
policy. Historical kernel times are used only in the separate simulation analysis.

## 4. How the existing pipeline hides communication

![Dependencies and overlap opportunities in the existing two-slot pipeline](docs/images/pipeline.svg)

For a redistribution bucket:

- **A:** prepare and pack input, then input all-to-all.
- **L:** compute and update its Local parameters.
- **N:** wait for A, reconstruct the assigned matrices, execute NS, pack results.
- **R:** wait for N, return all-to-all, unpack and update the stored shards.

Local computation can overlap input communication. Prefetch and return can overlap
work in neighboring buckets, subject to the runtime's queue order and two-slot
reuse dependencies. A Local-only bucket is a prefetch boundary in the tested
runtime. A collective's observed duration can include waiting for slower peers.

Bucket composition changes the work available in these overlap windows. A larger
bucket can improve placement but also increase the first input transfer and
communication-buffer capacity.

## 5. Measured results: 8 devices

**Protocol:** 8 × Ascend 910B3; fixed-gradient optimizer-only, 15 steps; profiles
on steps 6–7 on every rank; main metric is the median over steps 9–15 of the
slowest rank's Muon device-event time. CPU offload is disabled.

Kimi/Qwen use FSDP8/EP1/E-FSDP8; DeepSeek uses FSDP8/EP8/E-FSDP1;
Llama uses FSDP8. NS iterations are 5 except DeepSeek's 10.
Model widths remain Kimi 7168, Qwen30B-A3B, Llama8B, and DeepSeek Flash 4096;
depth and routed-expert counts vary. Qwen/Llama use external Muon layout adapters.

![Measured optimizer time reduction across all twelve configurations](docs/images/measured.svg)

| Model | Layers | Routed experts | Buckets: baseline → policy | Baseline ms | Policy ms | Reduction |
|---|---:|---:|---|---:|---:|---:|
| Kimi-K3 | 9 | 14 | 9 → 4 | 782.35 | 676.36 | 13.55% |
| Kimi-K3 | 13 | 4 | 13 → 7 | 765.67 | 644.82 | 15.78% |
| Kimi-K3 | 5 | 32 | 5 → 2 | 694.37 | 608.51 | 12.37% |
| Qwen3-MoE | 9 | 14 | 10 → 3 | 49.54 | 52.81 | -6.60% |
| Qwen3-MoE | 17 | 8 | 18 → 5 | 100.99 | 84.80 | 16.03% |
| Qwen3-MoE | 5 | 64 | 6 → 2 | 50.44 | 50.52 | -0.16% |
| Llama3 dense | 9 | — | 5 → 5 | 156.94 | 152.49 | 2.83% |
| Llama3 dense | 17 | — | 9 → 9 | 291.16 | 278.87 | 4.22% |
| Llama3 dense | 25 | — | 13 → 13 | 432.62 | 408.29 | 5.62% |
| DeepSeek-V4 Flash | 19 | 16 | 21 → 5 | 893.50 | 891.65 | 0.21% |
| DeepSeek-V4 Flash | 23 | 8 | 25 → 13 | 657.51 | 649.53 | 1.21% |
| DeepSeek-V4 Flash | 13 | 32 | 15 → 3 | 1219.60 | 1213.08 | 0.53% |

Reduction = (baseline − policy) / baseline. All twelve cases passed archived
final-parameter/momentum hash, NS geometry, Local-owner, and CPU/device-plan
checks. Small differences should be read alongside the stable-step ranges in
[the measured data](results/measured.csv).

### What changed inside Kimi?

![Kimi measured bucket-by-rank NS kernel time before and after composition](docs/images/kimi-heatmap.svg)

This is the **same paired run**: Kimi9/14, original 9 buckets versus policy
4 buckets. Each cell sums NS kernel time for a bucket/rank. The figure also shows
the Local and redistributed totals separately. Values are averaged over the two
profiled steps, so they are not the main 9–15 step device-event metric.
The complete Local/R breakdown is in [CSV](results/kimi-bucket-ns.csv).

Across the profiled window, maximum cumulative rank NS time fell from
724.10 to 614.40 ms. The policy preserves the expert storage pattern; it changes
which other work is available alongside it.

Changing order alone is not sufficient. In a separate paired run, Kimi measured
783.21 ms baseline, 675.70 ms forward policy, and 691.74 ms reversed policy.
DeepSeek measured 890.95, 891.64, and 926.77 ms respectively.

## 6. Large-scale simulations

These are **native CPU/meta placement and dependency simulations**, not cluster
measurements. Complete-model layouts are reconstructed and passed to the frozen
FlexShard planner/runtime. Historical 910B3 NS kernel times supply compute
durations; network, packing, and update durations are zero.

### Kimi-K3: the benefit changes with the expert layout

Full Kimi-K3: 93 layers, 896 routed experts.

| World size | FSDP / EP / E-FSDP | Buckets | Simulated baseline → policy, s | Reduction |
|---:|---|---|---|---:|
| 128 | 128 / 128 / 1 | 93 → 1 | 11.629 → 11.422 | 1.78% |
| 256 | 256 / 128 / 2 | 93 → 1 | 6.745 → 6.394 | 5.20% |
| 512 | 512 / 128 / 4 | 93 → 1 | 3.513 → 3.197 | 8.99% |
| 1024 | 1024 / 128 / 8 | 93 → 27 | 3.413 → 1.632 | 52.19% |

At 128 ranks, complete local experts dominate the workload. At 1024 ranks,
expert matrices need redistribution and successive ordinary buckets constrain
phase-level parallelism. Merging just the 47 ordinary buckets into one, while
keeping the original 46 expert buckets, reproduces the 1.632 s simulation.
The busiest rank's theoretical cumulative work falls only 0.008% in this case:
the modeled gain is predominantly in dependency scheduling.

### DeepSeek-V4 Flash: exposing parallel work across ordinary buckets

Full Flash layout: **43 layers, 256 routed experts**, EP128, FSDP equal to world
size, and NS10. The simulated reduction grows from **4.19% at 256 ranks** to
**44.59% at 512 ranks** and **69.20% at 1024 ranks**.

| World size | FSDP / EP / E-FSDP | Buckets | Simulated baseline → policy, ms | Reduction |
|---:|---|---|---|---:|
| 256 | 256 / 128 / 2 | 45 → 1 | 693.69 → 664.63 | 4.19% |
| 512 | 512 / 128 / 4 | 45 → 14 | 629.59 → 348.88 | 44.59% |
| 1024 | 1024 / 128 / 8 | 45 → 18 | 619.60 → 190.82 | 69.20% |

**Why does the baseline stay near 600 ms as ranks increase?** Its 22 ordinary
buckets each contain an indivisible `attention.wo_b` NS task, assigned about
27.94 ms by the historical timing model. Those bucket peaks sum to 614.79 ms.
More ranks can share other work, but do not split this matrix or remove the
successive bucket dependencies. Cross-layer composition puts tasks from
different layers into the same scheduling window, allowing more ranks to work
on them concurrently.

The difference between cumulative compute and pipeline completion makes this
effect visible:

| World size | Busiest rank's cumulative NS time: baseline → policy, ms | Pipeline completion: baseline → policy, ms | Baseline completion minus busiest-rank NS, ms |
|---:|---|---|---:|
| 256 | 680.94 → 664.63 | 693.69 → 664.63 | 12.75 |
| 512 | 368.20 → 348.88 | 629.59 → 348.88 | 261.39 |
| 1024 | 193.25 → 190.82 | 619.60 → 190.82 | 426.35 |

These NS times use the same historical kernel mapping as the simulation. The
last column is a dependency-scheduling gap, not measured network time or total
idle time across ranks. At 1024 ranks, cumulative NS work on the busiest rank
changes little, while the modeled pipeline gap disappears after regrouping.

At 256 ranks, approximately 98.2% of theoretical NS work is already Local, so
the original pipeline has much less of this gap. At 512/1024 ranks, finer
E-FSDP sharding makes the expert matrices require redistribution. This also
explains why the large-layout opportunity differs from the nearly unchanged
8-device DeepSeek measurements in Section 5, which use E-FSDP1.

### DeepSeek-V4.1 Flash: a Local-dominated layout

The full text-model layout has **40 layers and 384 routed experts**. EP128 and
E-FSDP2 are fixed; approximately 98.7% of theoretical NS work is Local.

| World size | DP replicas × FSDP | EP / E-FSDP | Buckets per replica | Simulated baseline → policy, ms | Reduction |
|---:|---|---|---|---|---:|
| 256 | 1 × 256 | 128 / 2 | 40 → 1 | 2459.25 → 2266.11 | 7.85% |
| 512 | 2 × 256 | 128 / 2 | 40 → 1 | 2459.25 → 2266.11 | 7.85% |
| 1024 | 4 × 256 | 128 / 2 | 40 → 1 | 2459.25 → 2266.11 | 7.85% |

The 512/1024 cases add independent DP replicas of the same FSDP256 layout, so
per-replica optimizer time stays unchanged. Native sharding rejected FSDP512/1024
for this configuration because the shared `w13` row dimension is not divisible.
The accepted layouts therefore test replication rather than strong scaling.

### Qwen3-235B-A22B: an additional scheduling case

Full layout: **94 layers, 128 routed experts**, EP128, NS5, and an external Muon
baseline recipe. Exact-shape historical timing coverage is only **3.60% by
theoretical cost**; most durations below rely on shape extrapolation.

| World size | FSDP / EP / E-FSDP | Buckets | Simulated baseline → policy, ms | Reduction |
|---:|---|---|---|---:|
| 256 | 256 / 128 / 2 | 96 → 30 | 761.28 → 181.26 | 76.19% |
| 512 | 512 / 128 / 4 | 96 → 37 | 759.04 → 99.01 | 86.96% |
| 1024 | 1024 / 128 / 8 | 96 → 25 | 759.04 → 58.05 | 92.35% |

The busiest rank's cumulative theoretical FLOPs are unchanged in all three
Qwen layouts. The simulated improvement again comes from removing phase-level
serialization, rather than reducing the amount of NS computation.

Across these layouts, the clearest opportunity is **work that is balanced over
the whole optimizer step but poorly aligned across successive buckets**.
DeepSeek's historical same-shape timing coverage is approximately 100% by cost;
actual multi-node communication and packing remain to be measured for all rows.
See [all simulation results and resource costs](docs/RESULTS.md) and the
[per-layout data](results/multimodel-simulation.csv).

## 7. Costs and open questions

- **Memory:** whole-bucket communication buffers scale with packed data. Reusable
  per-parameter processing scratch and NS intermediates scale with the largest
  active matrix geometry. Two transport slots must be accounted for separately.
- **Communication volume:** a new native owner may hold less of a matrix locally.
  Full Kimi128 increased modeled remote input+return volume from 150.15 to
  195.46 GiB, and optimizer temporary space from 2.54 to 3.59 GiB.
- **Offload:** a large first bucket may expose more initial H2D prefetch.
  This policy has no paired end-to-end NovaSwap result.
- **Score:** cumulative FLOPs do not capture phase waits, launch overhead,
  packing, or matrix-shape-dependent efficiency. The Qwen regression remains
  in the main table for this reason.
- **Planning:** pure R-only packing for Kimi9/14 took 0.82–0.97 ms per candidate.
  The archived full planning harness, including native metadata and three
  independent rank reconstructions, took 3.26–42.84 s across the twelve cases.

Larger buckets are a trade-off, not the objective. The current release has no
hardware-dependent memory budget or automatically tuned timing model.

## Repository map

| Path | Content |
|---|---|
| [distmuon_bucketing/](distmuon_bucketing/) | Pure-Python packing, Local assignment, counts and score |
| [examples/](examples/) | Toy example and captured-plan replay |
| [tests/](tests/) | Determinism, backfill, legal task boundaries, Local vectors and score tests |
| [results/](results/) | Sanitized measurement tables and captured-plan fixtures |
| [docs/RESULTS.md](docs/RESULTS.md) | Full simulation tables and interpretation |
| [docs/INTEGRATION.md](docs/INTEGRATION.md) | Metadata contract, backend boundary and reproduction protocol |
| [docs/images/](docs/images/) | English diagrams and charts, embedded above |
| [PROVENANCE.md](PROVENANCE.md) | Source versions, data origins and release scope |

## Related work and discussion

- [TorchTitan issue #6288](https://github.com/pytorch/torchtitan/issues/6288):
  discussion of bucket composition, load balance, and overlap.
- [Canzona](https://arxiv.org/abs/2602.06079): related capacity-constrained grouping
  and distributed matrix-optimizer scheduling. This prototype's Local-vector
  assignment and TorchTitan integration are separate implementation choices.
- [TorchTitan](https://github.com/pytorch/torchtitan): the native layout, owner
  allocation, and pipeline used in the experiments.

Feedback is especially useful on workload coverage, an appropriate bucket-policy
extension point, and simple ways to account for phase-level overlap without
requiring per-device calibration.

## License

Original code, documentation, figures, and data are provided under the
[DistMuon Bucketing Noncommercial No-Redistribution License 1.0](LICENSE).
It permits personal study, education, and noncommercial research, including
internal modifications. Commercial use and redistribution of original or
modified material require prior written permission. Please share a link to
this repository rather than republishing its contents.

This is a source-available project under a custom restrictive license.
GitHub's applicable platform permissions, including viewing and forking within
GitHub, remain in effect. Versions through commit `bf59667` were published under
[BSD-3-Clause](LICENSES/BSD-3-Clause-legacy.txt); the permissions already granted
for that material remain in effect. TorchTitan source is not vendored; its own
license applies when using it as a backend.
