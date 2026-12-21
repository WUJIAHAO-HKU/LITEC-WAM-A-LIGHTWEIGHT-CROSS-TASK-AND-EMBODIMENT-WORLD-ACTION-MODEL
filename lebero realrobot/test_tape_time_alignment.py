import unittest
from tape_time_alignment import align_history, TimestampHistoryBuffer


def stream(step, n=30):
    return [dict(time=i*step, sequence=i, payload=i) for i in range(n)]


class AlignmentTests(unittest.TestCase):
    def test_mixed_rates_causal_and_explicit_repeats(self):
        cams={'global':stream(1/6), 'wrist':stream(1/20)}
        states=stream(.01, 150)
        p=align_history(cams,states,1.,1.01)
        self.assertEqual(len(p['timing']),5)
        self.assertTrue(any(row[1] for row in p['timing']))
        self.assertAlmostEqual(p['grid'][-1]-p['grid'][0],.376)
        for role in cams:
            for i,t in zip(p['camera_indices'][role],p['grid']):
                self.assertLessEqual(cams[role][i]['time'],t+1e-9)
        self.assertFalse(p['execution_authorized'])

    def test_fast_stream_downsampled_not_time_compressed(self):
        cams={r:stream(.02,100) for r in ('global','wrist')}
        p=align_history(cams,stream(.01,150),1.,1.)
        self.assertTrue(all(b-a>=4 for a,b in zip(p['camera_indices']['global'],p['camera_indices']['global'][1:])))

    def test_stale_rejected(self):
        cams={r:stream(.05,17) for r in ('global','wrist')}
        with self.assertRaises(ValueError):align_history(cams,stream(.01,150),1.,1.01)

    def test_no_future_selection(self):
        cams={r:stream(.05,40) for r in ('global','wrist')}
        p=align_history(cams,stream(.01,150),1.,1.01)
        self.assertEqual(p['camera_indices']['global'][-1],20)

    def test_duplicate_cannot_be_retimestamped(self):
        b=TimestampHistoryBuffer();b.add_camera('global',1,1.,'a')
        self.assertFalse(b.add_camera('global',1,1.,'a'))
        with self.assertRaises(ValueError):b.add_camera('global',1,1.1,'a')

    def test_reverse_and_missing_inputs_rejected(self):
        b=TimestampHistoryBuffer();b.add_camera('global',4,1.,None)
        with self.assertRaises(ValueError):b.add_camera('global',3,1.1,None)
        with self.assertRaises(ValueError):b.aligned(1.)

    def test_post_inference_delay_remains_rejected(self):
        cams={r:stream(.05,40) for r in ('global','wrist')}
        with self.assertRaises(ValueError):align_history(cams,stream(.01,150),1.,1.2)


if __name__=='__main__':unittest.main()
