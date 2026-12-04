import unittest
from distmuon_bucketing import Work, pack, greedy_loads, assign_local
from distmuon_bucketing.policy import reference_counts, cumulative_score


class PolicyTests(unittest.TestCase):
    def test_backfill(self):
        work = [Work(f"R{i+1}", (c,)) for i, c in enumerate((100,90,80,70,60,50,20,10))]
        buckets, loads, audit = pack(work, 2, 3)
        self.assertEqual(loads, [(100,100), (80,70), (60,70)])
        self.assertEqual([p.name for p in buckets[0]], ["R1","R2","R8"])
        self.assertEqual(audit["average"], 80)
        self.assertEqual(pack(work,2,3), pack(reversed(work),2,3))
        self.assertTrue(all(x["after_peak"] <= x["capacity"] for x in audit["decisions"] if x["accepted"]))

    def test_one_parameter_can_contain_multiple_legal_tasks(self):
        work = [Work("a",(10,)),Work("b",(10,10)),Work("c",(10,)),
                Work("d",(10,10)),Work("e",(10,))]
        self.assertEqual(sorted(greedy_loads(work,8)), [0]+[10]*7)
        buckets,_,_=pack(work,8,2)
        self.assertEqual(sorted(p.name for b in buckets for p in b), list("abcde"))

    def test_bad_input(self):
        for work, ranks, count in [([],2,3),([Work("a",(1,))],0,2),
                                  ([Work("a",(0,))],2,2),
                                  ([Work("a",(1,)),Work("a",(2,))],2,2)]:
            with self.assertRaises(ValueError):
                pack(work,ranks,count)

    def test_local_complement(self):
        recipe, audit = assign_local([["R0"],["R1"]], {"L0":(40,0),"L1":(0,40)}, [1,1])
        self.assertEqual(recipe,[["R0","L0","L1"],["R1"]])
        self.assertEqual(audit["assigned"],[[40,40],[0,0]])
        self.assertEqual(audit["decisions"][1]["excess_numerator"],0)

    def test_local_example(self):
        _, audit = assign_local([[],[],[]], {"L1":(40,0),"L2":(0,40),"L3":(20,20)}, [60,30,10])
        self.assertEqual([x["bucket"] for x in audit["decisions"]],[0,0,1])
        self.assertEqual(audit["local_peak_total"],60)

    def test_zero_communication(self):
        recipe,_=assign_local([[],[]],{"L":(1,1)},[0,0])
        self.assertEqual(recipe,[["L"],[]])

    def test_no_local_mutation(self):
        b,local=[["R0"],["R1"]],{"B":(1,0),"A":(1,0)}
        self.assertEqual(assign_local(b,local,[1,1]),
                         assign_local(b,dict(reversed(list(local.items()))),[1,1]))
        self.assertEqual(b,[["R0"],["R1"]])

    def test_reference_counts(self):
        self.assertEqual(reference_counts(9),[(18,18),(9,9),(6,6),(5,5)])
        self.assertEqual(reference_counts(9,2),[(18,9),(9,5),(6,3),(5,3)])

    def test_cumulative_not_sum_of_peaks(self):
        rows=[dict(local=[0,0],redistributed=[100,0]),
              dict(local=[0,0],redistributed=[0,100])]
        self.assertEqual(cumulative_score(rows),100)


if __name__ == "__main__":
    unittest.main()
