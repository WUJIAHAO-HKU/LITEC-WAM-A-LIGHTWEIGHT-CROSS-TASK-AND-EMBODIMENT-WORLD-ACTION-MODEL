import json
import tempfile
import unittest
from pathlib import Path
from training.audit_recorded_execution_chain import audit_run, JOINTS


class ExecutionAuditTests(unittest.TestCase):
    def test_actual_write_and_post_write_measurement(self):
        with tempfile.TemporaryDirectory() as name:
            p=Path(name)
            (p/'summary.json').write_text(json.dumps(dict(execute_requested=True,model_command_cycles=1)))
            zero=[0.]*12;sent=[1.]*12
            rows=[dict(event='action_comparison',frame=1,raw_action_chunk=[zero]*8,sent_goal=sent),
                dict(event='prediction',frame=1,logged_monotonic=1.01,inference_completed_monotonic=1.01,
                     response=dict(raw_actions=[zero]*8,inference_seconds=.01,input_now=1.,oldest_input_age_after_inference_s=.02)),
                dict(event='independent_state_observation',host_sample_monotonic=1.,native_state=zero),
                dict(event='independent_state_observation',host_sample_monotonic=1.04,native_state=[.75]*12)]
            for side in ('left','right'):
                rows.extend([dict(event='command_attempt',frame=1,side=side,goal=dict.fromkeys(JOINTS,1.)),
                    dict(event='command_transmitted',frame=1,side=side,write_started_monotonic=1.02,write_completed_monotonic=1.03)])
            (p/'control.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
            r=audit_run(p)
            self.assertEqual(r['logged_sent_to_actual_write_max'],0.)
            self.assertEqual(r['selected_to_sent_correction']['maximum'],1.)
            self.assertAlmostEqual(r['tracking_gap_after_write_before_next_command']['left/gripper']['mean'],.25)
            self.assertAlmostEqual(r['measured_sample_delay_ms']['mean'],10.)

    def test_readonly_not_counted_as_execution(self):
        with tempfile.TemporaryDirectory() as name:
            p=Path(name);(p/'control.jsonl').write_text('')
            (p/'summary.json').write_text(json.dumps(dict(execute_requested=False,model_command_cycles=0)))
            self.assertIsNone(audit_run(p))


if __name__=='__main__':unittest.main()
