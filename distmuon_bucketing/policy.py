"""Candidate counts and scoring; native allocation remains a backend concern."""


def reference_counts(layers, redistributed_domains=1):
    if layers < 1 or redistributed_domains not in (1, 2):
        raise ValueError("Expected positive layers and one or two redistribution domains")
    counts = dict.fromkeys((2 * layers, layers, (2 * layers + 2) // 3, (layers + 1) // 2))
    return [(k, (k + 1) // 2 if redistributed_domains == 2 else k) for k in counts]


def cumulative_score(cost_rows):
    """Rows contain equal-length 'local' and 'redistributed' rank cost vectors."""
    if not cost_rows:
        return 0
    world = len(cost_rows[0]["local"])
    if not world or any(len(row["local"]) != world or len(row["redistributed"]) != world
                        for row in cost_rows):
        raise ValueError("Inconsistent rank vectors")
    return max(sum(row["local"][r] + row["redistributed"][r] for row in cost_rows)
               for r in range(world))
