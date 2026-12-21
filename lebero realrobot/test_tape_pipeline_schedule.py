"""Stub-clock, stub-bus end-to-end prefix scheduling; never opens hardware."""
import unittest
from test_doubles import Double
import numpy as np
from tape_pipeline_schedule import PipelineSchedule
from tape_action_chunk import ActionPrefix, review_cached_prefix
from tape_delivery import dispatch_pair, observation_deadline
from tape_observation_timing import validate_action_freshness
from tape_verified_stop import JOINTS


def observation(t):
    return [dict(host_sample_monotonic=t,camera={r:dict(received_monotonic=t) for r in ('global','wrist')})]


class ScheduleTests(unittest.TestCase):
    def pair_trial(self, early):
        now=[10.];events=[]
        buses={s:Double() for s in ('left','right')}
        for bus in buses.values():
            bus.sync_write.side_effect=lambda *a,**kw:now.__setitem__(0,now[0]+.003)
        plan=np.zeros((8,12));plan[:,[5,11]]=50
        plan[:,0]=np.arange(8)*.2
        prefix=ActionPrefix(2);schedule=PipelineSchedule()
        original=observation(10.)
        now[0]=10.05;prefix.load(plan,original,now[0],anchor=10.)
        def send(action,source,deadline):
            return dispatch_pair(buses,{s:dict(zip(JOINTS,a)) for s,a in zip(buses,action[0].reshape(2,6))},
                deadline=deadline,check=lambda:validate_action_freshness(source,now[0]),
                events=events,frame=1,contact={s:{} for s in buses},clock=lambda:now[0])
        self.assertTrue(send(plan,original,10.15))
        prefix.commit();schedule.delivered(now[0])
        due=schedule.due(prefix)
        begin=schedule.prepare_at(prefix,10.094) if early else due
        fresh_obs=observation(begin+.02)
        now[0]=max(due,begin+.070)
        fresh=np.concatenate([plan[1:],plan[-1:]])
        guard=Double();guard.last=plan[0];guard.step=np.full(12,4.)
        selected,reuse,_=review_cached_prefix(prefix,fresh,begin+.02,plan[0],guard,fresh_obs,lambda:now[0])
        self.assertTrue(reuse)
        deadline=min(observation_deadline(fresh_obs),observation_deadline(original,.244),prefix.next_due+.15)
        sent=send(selected,fresh_obs,deadline)
        if sent:
            schedule.delivered(now[0]);prefix.commit()
        return sent,events,buses

    def test_due_then_compute_reproduces_missing_second_step(self):
        sent,events,_=self.pair_trial(False)
        self.assertFalse(sent)
        self.assertEqual(events[-1]['event'],'delivery_deferred_no_writes')

    def test_prepare_then_due_delivers_both_slots_with_same_limits(self):
        sent,events,buses=self.pair_trial(True)
        self.assertTrue(sent)
        for bus in buses.values():self.assertEqual(bus.sync_write.call_count,2)
        left=[e for e in events if e['event']=='command_attempt' and e['side']=='left']
        self.assertEqual([e['goal']['shoulder_pan'] for e in left],[0.,.2])
        self.assertGreaterEqual(left[1]['write_started_monotonic']-left[0]['write_started_monotonic'],.094)

    def test_late_delivery_does_not_allow_catchup_burst(self):
        s=PipelineSchedule();p=ActionPrefix(2)
        s.delivered(10.)
        with self.assertRaisesRegex(ValueError,'burst'):s.delivered(10.02)
        s.delivered(10.3)
        self.assertAlmostEqual(s.due(p),10.394)

    def test_reset_and_invalid_clock(self):
        s=PipelineSchedule();s.delivered(10.);s.reset()
        self.assertEqual(s.prepare_at(ActionPrefix(2),12.),12.)
        with self.assertRaises(ValueError):s.delivered(float('nan'))

    def test_early_capture_spends_live_budget_waiting(self):
        s=PipelineSchedule();p=ActionPrefix(2);s.delivered(10.)
        due=s.due(p)
        old_capture=s.prepare_at(p,10.)
        # Cameras sampled 31ms before the anchor; 31ms inference completes
        # before due. The SAME 60ms reserve rejects this unnecessarily old view.
        old=observation(old_capture)
        for c in old[0]['camera'].values():c['received_monotonic']-=.031
        old_send=max(due,old_capture+.031)
        self.assertLess(observation_deadline(old)-old_send,.060)
        new_capture=s.capture_at(p)
        new=observation(new_capture)
        for c in new[0]['camera'].values():c['received_monotonic']-=.031
        new_send=max(due,new_capture+.031)
        self.assertGreaterEqual(observation_deadline(new)-new_send,.060)
        self.assertEqual(due,s.due(p))
        self.assertGreater(new_capture,old_capture)

    def test_capture_phase_is_not_permission_for_late_input(self):
        s=PipelineSchedule();p=ActionPrefix(2);s.delivered(10.)
        source=observation(s.capture_at(p))
        for c in source[0]['camera'].values():c['received_monotonic']-=.10
        self.assertLess(observation_deadline(source)-s.due(p),.060)
        with self.assertRaises(ValueError):PipelineSchedule(capture_lead=.2)

    def test_camera_phase_allows_second_write_with_original_deadlines(self):
        now=[10.031];events=[]
        buses={s:Double() for s in ('left','right')}
        for bus in buses.values():
            bus.sync_write.side_effect=lambda *a,**kw:now.__setitem__(0,now[0]+.003)
        plan=np.zeros((8,12));plan[:,[5,11]]=50.;plan[:,0]=np.arange(8)*.2
        old=observation(10.)
        for c in old[0]['camera'].values():c['received_monotonic']-=.031
        prefix=ActionPrefix(2);prefix.load(plan,old,now[0],anchor=10.)
        schedule=PipelineSchedule()
        def send(action,source,deadline):
            return dispatch_pair(buses,{s:dict(zip(JOINTS,a)) for s,a in zip(buses,action[0].reshape(2,6))},
                deadline=deadline,check=lambda:validate_action_freshness(source,now[0]),
                events=events,frame=1,contact={s:{} for s in buses},clock=lambda:now[0])
        self.assertTrue(send(plan,old,observation_deadline(old)))
        prefix.commit();schedule.delivered(now[0])
        captured=schedule.capture_at(prefix);fresh_obs=observation(captured)
        for c in fresh_obs[0]['camera'].values():c['received_monotonic']-=.031
        now[0]=max(schedule.due(prefix),captured+.031)
        guard=Double(last=plan[0],step=np.full(12,4.))
        fresh=np.concatenate([plan[1:],plan[-1:]])
        selected,reuse,_=review_cached_prefix(prefix,fresh,captured,plan[0],guard,fresh_obs,lambda:now[0])
        self.assertTrue(reuse)
        deadline=min(observation_deadline(fresh_obs),observation_deadline(old,.244),prefix.next_due+.15)
        self.assertTrue(send(selected,fresh_obs,deadline))
        schedule.delivered(now[0]);prefix.commit()
        self.assertFalse(prefix.active)
        self.assertEqual(sum(e['event']=='command_transmitted' for e in events),4)


if __name__=='__main__':unittest.main()
