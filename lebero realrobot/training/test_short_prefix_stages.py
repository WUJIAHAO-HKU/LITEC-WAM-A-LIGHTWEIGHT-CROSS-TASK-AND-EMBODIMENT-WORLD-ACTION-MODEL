import unittest
from training.audit_short_prefix_stages import assess


class ShortPrefixTests(unittest.TestCase):
    def test_long_horizon_error_not_hidden_in_first_step(self):
        pred=[[0.]*12 for _ in range(8)];pred[7][0]=8.
        audit=dict(checkpoint='offline',episodes={'e':dict(windows=[dict(frame=10,prediction=pred,target=[[0.]*12]*8)],pairs=[])})
        spec={'episodes':{'e':{'grasp':[9,20]}}}
        r=assess(audit,spec)
        self.assertEqual(r['phase_prefix_errors']['grasp']['1']['maximum'],0.)
        self.assertEqual(r['phase_prefix_errors']['grasp']['8']['maximum'],8.)

    def test_inadmissible_expert_groups_remain_visible(self):
        pairs=[dict(source_frame=10,slot=i,expert_reference={'rejected':i==7},model={'rejected':i==7}) for i in range(1,8)]
        a=dict(checkpoint='offline',episodes={'e':dict(windows=[],pairs=pairs)})
        r=assess(a,{'episodes':{'e':{'placement':[0,20]}}})
        self.assertEqual(r['prefix_consistency']['8']['complete_groups'],1)
        self.assertEqual(r['prefix_consistency']['8']['expert_admissible'],0)
        self.assertEqual(r['prefix_consistency']['2']['all_cached_steps_agreed'],1)


if __name__=='__main__':unittest.main()
