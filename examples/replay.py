"""Replay Local placement and selection using captured native-plan metadata."""
import json
from pathlib import Path
from distmuon_bucketing import assign_local
from distmuon_bucketing.policy import cumulative_score


def replay(path):
    fixture = json.loads(path.read_text(encoding="utf-8"))
    local = fixture["local_vectors"]
    for candidate in fixture["candidates"]:
        r_only = [[n for n in bucket if n not in local] for bucket in candidate["recipe"]]
        recipe, audit = assign_local(r_only, local, candidate["reference_bytes"])
        assert recipe == candidate["recipe"], "Local recipe mismatch"
        assert audit["assigned"] == [row["local"] for row in candidate["cost_rows"]]
        assert cumulative_score(candidate["cost_rows"]) == candidate["score"]
    selected = min(fixture["candidates"],
                   key=lambda c: (c["score"], len(c["recipe"]), c["target"]))
    assert selected["target"] == fixture["selected_target"]
    print(f"{fixture['case']}: {len(fixture['candidates'])} candidates verified; "
          f"reference K={selected['target']}, physical buckets={len(selected['recipe'])}")
    return fixture


def main():
    root = Path(__file__).resolve().parents[1] / "results" / "fixtures"
    for path in sorted(root.glob("*.json")):
        replay(path)
    print("Captured metadata replay only; no native planner or device execution.")


if __name__ == "__main__":
    main()
