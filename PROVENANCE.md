# Provenance and release scope

Prepared on 2026-12-04 from the archived automatic-bucketing experiments.

## License history

On 2026-12-08, the repository license was changed to the custom
[DistMuon Bucketing Noncommercial No-Redistribution License 1.0](LICENSE).
The code, measurements, and captured plans were not changed by this update.
Versions through `bf59667a08d6266eea1f395f0176428c1de291b8` were published under
BSD-3-Clause; existing grants remain in effect. The earlier license text is
preserved in [LICENSES/BSD-3-Clause-legacy.txt](LICENSES/BSD-3-Clause-legacy.txt).

## Algorithm identity

- R-only first-fit helper: experiment revision18, `redistributed_ffd.py`.
- Local-vector/quota helper: experiment revision19, `local_assignment.py`.
- Cumulative-rank score: introduced in revision20.
- Paired measurements: revision22 (Kimi/Qwen/Llama) and revision23 (DeepSeek).
- Full-layout simulations: revision24/25 and the 2026-12-04 multimodel analysis.
- Frozen native TorchTitan/FlexShard engine:
  `2e030e15207754d102cff6dc28a8141391917370`.
- DeepSeek-V4.1 metadata capture: TorchTitan-NPU `485ceb2b`, with its matching
  TorchTitan 0.4.0 dependency.

The two published core helper files preserve the tested implementations exactly.
`policy.py` exposes the count/score rules; it is a small public-facing utility,
not a replacement native planner.

## Data

| Public artifact | Archived origin |
|---|---|
| `results/measured.csv` | revision23 aggregated twelve-case device performance table |
| `results/kimi-bucket-ns.csv` | revision22 Kimi9/14 per-bucket Local/R kernel summary |
| `results/multimodel-simulation.csv` | 2026-12-04 DeepSeek/Qwen full-layout analysis |
| `results/fixtures/*.json` | revision21 four-candidate Kimi/DeepSeek native-plan captures, same selected policy recipes used subsequently |
| `docs/RESULTS.md` | consolidated reports, including additional Kimi simulations |

Public tables retain timing precision and reported regressions. The Kimi heatmap
uses the paired run underlying the current device table, rather than the older
illustrative profile in the upstream issue.

Fixtures contain only parameter names, fixed-rank Local costs, reference byte
weights, candidate recipes, native cost vectors, and scores. Server addresses,
credentials, absolute workspace paths, launch logs, and raw traces are excluded.
Core source and exported-data SHA256 values are in
[`results/provenance.json`](results/provenance.json).

## Validation

The original device experiments checked final all-rank parameter/momentum hashes,
NS geometry, Local ownership, and CPU/device-plan agreement. This publication
adds dependency-free unit tests and deterministic captured-plan replay; publishing
the artifacts did not rerun the accelerator experiments.

Simulations model native dependency order with historical NS timings, zero
network/packing/update durations, and no CPU offload. They are not measured
multi-node speedups. Qwen full-model exact-shape timing coverage is 3.60%.

## Attribution

TorchTitan supplies native sharding, compute placement and runtime machinery in
the experiments. Its source is not copied into this repository.

Canzona motivated the investigation of capacity-constrained grouping for
matrix-based optimizers. The first-fit backfill policy, Local-vector rule and
framework boundary described here are this prototype's implementation choices,
not a reproduction of the full Canzona framework.
