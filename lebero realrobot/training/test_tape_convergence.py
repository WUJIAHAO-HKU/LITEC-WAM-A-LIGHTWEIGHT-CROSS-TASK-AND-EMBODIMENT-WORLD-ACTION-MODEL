import unittest
from tape_convergence import ConvergenceTracker


def row(step,value=.2):
    metrics={'first_mae':value,'gripper_mae':value,'moving_window_mae':value,
        'world_latent_mse':.003,'next_state_mse':.00003}
    return {'step':step,'metrics':{f'ep{i}':dict(metrics) for i in range(4)}}


class Tests(unittest.TestCase):
    def test_requires_two_lr_reductions_and_three_stable_windows(self):
        t=ConvergenceTracker(4);actions=[t.observe(row(i*500))['action'] for i in range(12)]
        self.assertEqual(actions[3],'reduce_lr');self.assertEqual(actions[7],'reduce_lr')
        self.assertEqual(actions[11],'demonstrated_fit_converged')

    def test_improvement_keeps_training(self):
        t=ConvergenceTracker(4)
        for i in range(12):self.assertEqual(t.observe(row(i*500,.5-.02*i))['action'],'continue')

    def test_single_episode_regression_not_hidden_by_others(self):
        t=ConvergenceTracker(4)
        for i in range(4):
            r=row(i*500);r['metrics']['ep3']['gripper_mae']+=.02*i
            self.assertEqual(t.observe(r)['action'],'continue')

    def test_resume_identical_and_duplicate_step_does_not_count(self):
        t=ConvergenceTracker(4)
        for i in range(3):t.observe(row(i*500))
        u=ConvergenceTracker(4,t.state_dict())
        self.assertEqual(u.observe(row(1000))['action'],'duplicate_evaluation_ignored')
        for i in range(3,12):self.assertEqual(t.observe(row(i*500)),u.observe(row(i*500)))
        self.assertEqual(t.state_dict(),u.state_dict())

    def test_world_loss_must_also_stabilize(self):
        t=ConvergenceTracker(4)
        for i in range(4):
            r=row(i*500);r['metrics']['ep0']['world_latent_mse']+=i*.001
            self.assertEqual(t.observe(r)['action'],'continue')

    def test_rejects_nonfinite(self):
        with self.assertRaises(ValueError):ConvergenceTracker().observe(row(0,float('nan')))


if __name__=='__main__':unittest.main()
