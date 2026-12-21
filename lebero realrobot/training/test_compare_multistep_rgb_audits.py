import copy
import unittest

from training.compare_multistep_rgb_audits import compare, metrics


def fixture(error):
    return dict(checkpoint='test-only', skipped=[],
        episodes={'demo': dict(windows=[dict(frame=8, time_from_start=1.,
            measured=[0.]*12, target=[[0.]*12]*8,
            prediction=[[error]*12]*8)], pairs=[])}, review_summary={})


class ComparisonTests(unittest.TestCase):
    def test_metrics_in_original_units(self):
        r=compare(fixture(2.), fixture(1.))
        self.assertEqual(r['before']['tail_mae'], 2.)
        self.assertEqual(r['after']['tail_p99'], 1.)
        self.assertEqual(r['relative_error_reduction_percent']['tail_mae'], 50.)

    def test_mismatch_rejected(self):
        a,b=fixture(2.), fixture(1.)
        b['episodes']['demo']['windows'][0]['frame']=9
        with self.assertRaises(ValueError): compare(a,b)

    def test_changed_labels_rejected(self):
        a,b=fixture(2.), fixture(1.)
        b['episodes']['demo']['windows'][0]['target']=[[3.]*12]*8
        with self.assertRaises(ValueError): compare(a,b)

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError): compare(fixture(1.),fixture(float('nan')))

    def test_expert_inadmissible_separate(self):
        a,b=fixture(2.), fixture(1.)
        for r in (a,b):
            r['episodes']['demo']['pairs']=[dict(source_frame=8,fresh_frame=15,slot=7,
                expert_reference={'rejected':True},model={'rejected':True})]
            r['review_summary']={'7':dict(pairs=1,model_rejected=1,expert_rejected=1)}
        scores=compare(a,b)['consistency_by_action_step']['8']
        self.assertEqual(scores['expert_admissible_pairs'],0)
        self.assertEqual(scores['expert_rejected'],1)


if __name__=='__main__': unittest.main()
