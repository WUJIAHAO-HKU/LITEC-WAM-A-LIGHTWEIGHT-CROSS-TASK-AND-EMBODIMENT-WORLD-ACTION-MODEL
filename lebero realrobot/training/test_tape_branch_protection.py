import unittest
import torch
from tape_branch_protection import (groups_for_views,mask_view_gradients,view_protected_gradients,
                                    project_optimizer_step,isolated_schedule,variation_family)
from tape_visual_variations import VARIANTS


class BranchTests(unittest.TestCase):
    def test_gradient_does_not_leak_to_unchanged_camera(self):
        a,b=mask_view_gradients([torch.ones(2),torch.ones(3)],[[0],[1]],(0,))
        self.assertEqual(float(a.sum()),2);self.assertEqual(float(b.sum()),0)
    def test_projection_is_per_view_not_cross_cancellation(self):
        g,stats=view_protected_gradients([torch.tensor([1.]),torch.tensor([1.])],
                                       [torch.tensor([-5.]),torch.tensor([5.])],[[0],[1]])
        torch.testing.assert_close(g[0],torch.tensor([1.]))
        torch.testing.assert_close(g[1],torch.tensor([2.]))
    def test_adam_direction_is_checked_after_preconditioning(self):
        p=[torch.nn.Parameter(torch.tensor([2.,1.])),torch.nn.Parameter(torch.tensor([0.,0.]))]
        old=[torch.tensor([1.,1.]),torch.tensor([1.,1.])]
        cg=[torch.tensor([1.,0.]),torch.tensor([1.,1.])]
        report=project_optimizer_step(p,old,cg,[[0],[1]])
        torch.testing.assert_close(p[0],old[0]);torch.testing.assert_close(p[1],torch.zeros(2))
        self.assertGreater(report['view_0_update_dot_before'],0)
        self.assertLessEqual(report['view_0_update_dot_after'],1e-6)
    def test_zero_gradient_step_is_finite(self):
        p=[torch.nn.Parameter(torch.ones(2))]
        project_optimizer_step(p,[torch.zeros(2)],[torch.zeros(2)],[[0]])
        self.assertTrue(torch.isfinite(p[0]).all())
    def test_groups_are_complete_and_disjoint(self):
        adapters=torch.nn.ModuleList([torch.nn.Linear(2,2),torch.nn.Linear(2,2)])
        params=list(adapters.parameters())
        self.assertEqual(groups_for_views(params,adapters),[[0,1],[2,3]])
        with self.assertRaises(ValueError):groups_for_views(params,adapters[:1])
    def test_training_schedule_never_uses_dev_or_other_camera(self):
        families=[]
        for step in range(5):
            ids,active,family=isolated_schedule(VARIANTS,step);families.append(family)
            for i in ids:
                self.assertEqual(VARIANTS[i]['split'],'train');self.assertEqual(variation_family(VARIANTS[i]),family)
            self.assertEqual(active,(1,) if family.startswith('wrist') else (0,))
        self.assertEqual(families.count('global_shift'),3)


if __name__=='__main__':unittest.main()
