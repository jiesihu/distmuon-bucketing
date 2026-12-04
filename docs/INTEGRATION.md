# Integration and reproduction

## Release scope

This release makes the algorithmic core executable without PyTorch or device
access. The two packing helpers are identical to the tested helpers. Candidate
count and scoring utilities expose the policy used by the experiment adapter.

The captured fixtures replay Local placement and candidate selection from native
plans. They do not reconstruct a new native plan or rerun accelerator kernels.
Full model capture, the NPU execution harness, and private-version native adapters
are not included in this initial release.

## Backend contract

An integration needs:

1. **Redistribution tasks:** for each parameter, a tuple of positive integer
   costs for legal native compute regions. Use native region boundaries, not
   arbitrary matrix slices. The whole parameter stays in one bucket.
2. **Domains:** actual participant groups and rank count. Pack incompatible
   redistribution groups separately. The measured models have one domain;
   larger layouts can have two.
3. **Local vectors:** one nonnegative integer cost per global rank per Local
   parameter. Include zero entries for ranks with no such shard.
4. **A native reference planner:** given an R-only sequence, return reference
   max-rank send/receive bytes per bucket.
5. **A native final planner:** given a complete sequence, return each bucket's
   Local and redistributed cost vectors. Preserve actual sequence order and
   native cumulative load tie-breaks.

Pseudocode for one reference count:

```python
packed_domains = {
    domain: pack(work, domain_rank_count, reference_count)[0]
    for domain, work in redistributed.items()
}
R_buckets = interleave_nonempty_domains(packed_domains)
reference = native_plan(R_buckets)  # one R-only planning pass
recipe, audit = assign_local(R_buckets, local_vectors, reference.input_bytes)
final = native_plan(recipe)        # true owners for the complete sequence
S = cumulative_score(final.cost_rows)
```

This sketch omits framework-specific metadata and validation; it is not an API
call that can be pasted into unmodified TorchTitan.

For two redistribution domains, halve the reference count with ceiling before
packing. Use each domain's real size, then interleave ordinary and expert-domain
buckets. Local-only parameters do not create another redistribution domain.

Check parameter coverage, NS regions, Local owners, and communication-group
compatibility after final native planning. The LPT estimate is not installed as
the runtime's rank assignment.

## Numeric units

Use one consistent integer NS-cost unit everywhere. The experiment uses
`batch * ns_steps * min_dim**2 * (2*max_dim + min_dim)`.
Multiply by two only when converting to the reported FLOP convention.

Do not multiply a parameter's cost by the number of replicas in its communication
group when packing that one group. Expand equivalent groups only when building
the full-world Local/cost vectors and aggregate reports.

## Replaying the published artifacts

```bash
python -m examples.toy
python -m examples.replay
python -m unittest discover -s tests -v
```

The replay reconstructs the fixed-rank Local vectors from captured per-parameter
native costs. It removes Local names from each archived recipe, reruns Local
assignment with the captured R-only communication weights, and compares exact
recipes, vectors, and audit decisions. It then checks each final cumulative score
and selects among all four candidates. No native owner allocation is rerun.

## Repeating the device experiment with an integration

Use the exact same model, shard layout, gradient inputs, optimizer settings,
dtype, seed, and NS geometry for baseline and candidate. Keep the original recipe
as the baseline, and export the selected candidate's final native plan.

- Hardware used here: eight Ascend 910B3 devices.
- Workload: optimizer-only with fixed gradients; 15 steps.
- Profile steps 6 and 7 on all ranks.
- For steps 9 through 15, take the maximum rank Muon device-event time per step;
  report the median of those seven maxima.
- Compare canonical all-rank final parameter and momentum hashes, NS geometry,
  Local owners, and captured CPU versus device plan.
- Report per-step timings, peak allocated memory, and per-parameter NS durations.

Forward/backward and CPU offload are excluded from the main table. Changes in
optimizer-only time do not directly give an end-to-end training speedup.

## Large-scale simulations

The archived simulations built real model metadata on CPU/meta, used native
SPMD/FSDP layouts and FlexShard owner assignment, and executed the original
two-slot runtime against virtual streams. Each NS duration was drawn from
historical device measurements or extrapolated by geometry. Network, packing,
and update times were set to zero. This is a dependency analysis, not a
communication-performance model.

The underlying full native adapter is version-sensitive. Its tested engine
identity is recorded in [PROVENANCE.md](../PROVENANCE.md); this release publishes
the resulting compact tables rather than claiming a portable cluster simulator.
