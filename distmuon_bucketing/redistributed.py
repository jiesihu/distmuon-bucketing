"""CPU-only first-fit buckets; jobs are unchanged legal NS compute chunks."""
from dataclasses import dataclass
from heapq import heapify, heappop, heappush


@dataclass(frozen=True)
class Work:
    name: str
    tasks: tuple[int, ...]


def greedy_loads(parameters, ranks):
    heap = [(0, rank) for rank in range(ranks)]
    heapify(heap)
    jobs = sorted((-cost, p.name, i) for p in parameters
                  for i, cost in enumerate(p.tasks))
    for negative_cost, _, _ in jobs:
        load, rank = heappop(heap)
        heappush(heap, (load - negative_cost, rank))
    return tuple(load for load, rank in sorted(heap, key=lambda pair: pair[1]))


def pack(parameters, ranks, target):
    """One compatible communication group; no Local costs or hardware model."""
    parameters = tuple(parameters)
    if ranks < 1 or target < 1 or not parameters:
        raise ValueError('Expected positive ranks/target and nonempty parameters')
    if len({p.name for p in parameters}) != len(parameters):
        raise ValueError('Duplicate parameter')
    if any(not p.tasks or any(c <= 0 for c in p.tasks) for p in parameters):
        raise ValueError('Expected positive compute chunk costs')
    ordered = sorted(parameters, key=lambda p: (-max(p.tasks), p.name))
    denominator = ranks * target
    average = (sum(sum(p.tasks) for p in ordered) + denominator - 1) // denominator
    suffix = [0] * (len(ordered) + 1)
    for i in range(len(ordered) - 1, -1, -1):
        suffix[i] = max(suffix[i + 1], max(greedy_loads((ordered[i],), ranks)))
    buckets, loads, decisions = [], [], []
    for i, parameter in enumerate(ordered):
        for b in range(len(buckets) + 1):
            existing = b < len(buckets)
            before = max(loads[b]) if existing else 0
            capacity = max(average, suffix[i], before)
            trial = (*buckets[b], parameter) if existing else (parameter,)
            after = greedy_loads(trial, ranks)
            accepted = max(after) <= capacity
            decisions.append(dict(parameter=parameter.name, bucket=b, capacity=capacity,
                                  before_peak=before, after_peak=max(after), accepted=accepted))
            if accepted:
                if existing:
                    buckets[b], loads[b] = trial, after
                else:
                    buckets.append(trial)
                    loads.append(after)
                break
        else:
            raise AssertionError('Singleton must fit its own capacity')
    return buckets, loads, dict(average=average, decisions=decisions)
