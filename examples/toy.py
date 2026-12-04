from distmuon_bucketing import Work, pack, assign_local


def main():
    parameters = [Work(f"R{i + 1}", (cost,))
                  for i, cost in enumerate((100, 90, 80, 70, 60, 50, 20, 10))]
    buckets, loads, audit = pack(parameters, ranks=2, target=3)
    print(f"Fixed average capacity: {audit['average']}")
    for step in audit["decisions"]:
        print(f"{step['parameter']} -> B{step['bucket']}: peak={step['after_peak']}, "
              f"C={step['capacity']}, {'accept' if step['accepted'] else 'reject'}")
    for b, (parameters, load) in enumerate(zip(buckets, loads)):
        print(f"B{b}: {[p.name for p in parameters]}, estimated R loads={load}")
    recipe, local = assign_local([[p.name for p in b] for b in buckets],
                                {"L1": (40, 0), "L2": (0, 40), "L3": (20, 20)},
                                [60, 30, 10])
    print("After Local placement:", recipe)
    print("Fixed-rank Local vectors:", local["assigned"])
    print("The LPT rank estimates are not executable FlexShard assignments.")


if __name__ == "__main__":
    main()
