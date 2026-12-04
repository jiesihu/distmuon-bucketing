"""Assign whole Local parameters using quota excess, then stable bucket order."""


def assign_local(buckets, local, volumes):
    """local maps parameter names to fixed-rank integer cost vectors.

    This function has no planner callbacks, hardware inputs, or rank relocation.
    Communication weights are frozen reference input bytes from the R-only plan.
    """
    result = [list(b) for b in buckets]
    if not local:
        return result, dict(assigned=[], decisions=[])
    world = len(next(iter(local.values())))
    if not result or len(volumes) != len(result) or any(v < 0 for v in volumes):
        raise ValueError('Expected nonempty buckets and nonnegative volume weights')
    if not world or any(len(v) != world or min(v) < 0 for v in local.values()):
        raise ValueError('Invalid Local cost vectors')
    volume = sum(volumes)
    total = max(sum(v[r] for v in local.values()) for r in range(world))
    assigned = [[0] * world for _ in result]
    decisions = []
    for name in sorted(local, key=lambda n: (-max(local[n]), n)):
        costs = local[name]
        def excess(i):
            # Integer arithmetic preserves exact ties. Division by volume is
            # common to all buckets, so it cannot change the ordering.
            before = max(assigned[i])
            after = max(a + b for a, b in zip(assigned[i], costs, strict=True))
            return (max(0, after * volume - total * volumes[i])
                    - max(0, before * volume - total * volumes[i])) if volume else 0
        chosen = min((i for i in range(len(result)) if not volume or volumes[i]),
                     key=lambda i: (excess(i), i))
        decisions.append(dict(name=name, bucket=chosen, excess_numerator=excess(chosen)))
        result[chosen].append(name)
        assigned[chosen] = [a + b for a, b in zip(assigned[chosen], costs, strict=True)]
    return result, dict(reference_bytes=volumes, local_peak_total=total,
                        assigned=assigned, decisions=decisions)
