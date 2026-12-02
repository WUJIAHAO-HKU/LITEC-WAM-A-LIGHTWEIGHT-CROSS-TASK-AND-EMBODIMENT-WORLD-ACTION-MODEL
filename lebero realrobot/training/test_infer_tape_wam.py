import unittest
import numpy as np
import torch
from infer_tape_wam import validate_history, bound_output, TapeInPolicy
from multitask_wam import MultiTaskWAM
from so101_wam import SparseRouteWAM, normalize, denormalize


class TapeInferenceTests(unittest.TestCase):
    def test_input_rejects_bad_images_missing_history_and_bad_states(self):
        frames=[np.zeros((64,64,3),dtype=np.uint8)]*5
        states=np.zeros((5,12),dtype=np.float32)
        validate_history(frames,frames,states)
        with self.assertRaises(ValueError):
            validate_history(frames[:4],frames,states)
        with self.assertRaises(ValueError):
            validate_history([f.astype(float) for f in frames],frames,states)
        states[0,5]=-1
        with self.assertRaises(ValueError):
            validate_history(frames,frames,states)

    def test_bounds_are_explicit_and_large_or_nonfinite_errors_rejected(self):
        action=np.zeros((8,12),dtype=np.float32)
        action[0,5]=100.4
        bounded, correction, count=bound_output(action)
        self.assertEqual(bounded[0,5],100)
        self.assertAlmostEqual(correction,.4,places=3)
        self.assertEqual(count,1)
        action[0,5]=104
        with self.assertRaises(ValueError):
            bound_output(action)
        action[0,5]=np.nan
        with self.assertRaises(ValueError):
            bound_output(action)

    def test_prediction_shapes_and_future_match_returned_actions(self):
        torch.set_num_threads(1)
        policy=TapeInPolicy.__new__(TapeInPolicy)
        policy.device=torch.device('cpu')
        policy.model=MultiTaskWAM(SparseRouteWAM(hidden=32,experts=4,top_k=2,use_wrist=True),rank=8).eval()
        # Deterministic stand-in isolates wrapper/domain tests from untrained flow randomness.
        policy.model.flow_prediction=lambda out: torch.zeros(1,8,12)
        frames=[np.zeros((64,64,3),dtype=np.uint8)]*5
        states=np.zeros((5,12),dtype=np.float32)
        result=policy.predict(frames,frames,states)
        self.assertEqual(result['actions'].shape,(8,12))
        self.assertEqual(result['future_latent'].shape,(8,2,32))
        self.assertEqual(result['predicted_native_states'].shape,(8,12))
        np.testing.assert_equal(result['actions'][:,5],50)
        # Verify that the dynamics model is called with the bounded output.
        seen=[]
        original=policy.model.world
        def capture(v,s,t,a,context=None):
            seen.append(a.detach().clone())
            return original(v,s,t,a,context)
        policy.model.world=capture
        def overshooting_flow(out):
            action=torch.zeros(1,8,12)
            action[:,:,5]=1.004
            return action
        policy.model.flow_prediction=overshooting_flow
        result=policy.predict(frames,frames,states)
        self.assertEqual(result['clipped_elements'],8)
        np.testing.assert_equal(result['actions'][:,5],100)
        expected=normalize(torch.tensor(result['actions']))[None]
        torch.testing.assert_close(seen[-1],expected)


if __name__=='__main__': unittest.main()
