"""Explicit supervised qualification bridge; never promotes a candidate.

Inference retains real receipt times and rejects stale/out-of-domain outputs.
No hardware access in this module. Authorization belongs to a bounded trial,
not to the checkpoint, whose NOT_DEPLOYABLE metadata is left unchanged.
"""
import sys
import time
from collections import deque
from pathlib import Path
import numpy as np

from tape_model_control import ProposalGuard
from tape_time_alignment import TimestampHistoryBuffer


class SmallMotionGuard(ProposalGuard):
    # Measured on this rig's left base: response starts near a 0.8-native
    # demand, settling with ~0.67 residual. A 0.6 cap / 0.15 resume tolerance
    # prevented motion. This bounded qualification profile is not a claim
    # that all joints/loads have been calibrated; nonresponders still stop.
    MAX_DEMAND = .9
    HOLD_ERROR = .85
    RESUME_ERROR = .75
    def __init__(self,initial,gripper_config):
        super().__init__(initial,gripper_config)
        self.hold_started=None
        self.tracking_status={}

    def propose(self, chunk, measured, observations, now):
        q = self.pose(measured)
        if np.max(np.abs(q-self.initial)) > 1.5:
            raise ValueError('Measured motion exceeds 1.5-unit supervised envelope')
        error=np.abs(q-self.last)
        # Numerical tolerance only: do not reject 1.0000000000000142 as a
        # physical excess. The one-unit safety threshold is unchanged.
        if np.max(error) > 1.+1e-9:
            raise ValueError('Tracking error exceeds 1-unit supervised threshold')
        sent, contact = super().propose(chunk, measured, observations, now)
        # Stop advancing targets well BEFORE the one-unit trip threshold.
        # All joints hold their previous goals while an actuator catches up;
        # this avoids changing bimanual coordination while one arm is lagging.
        if self.hold_started is None and np.max(error)>self.HOLD_ERROR:
            self.hold_started=now
        if self.hold_started is not None:
            if np.max(error)<=self.RESUME_ERROR:
                self.hold_started=None
            elif now-self.hold_started>=.8:
                joint=int(error.argmax())
                raise ValueError(f'Following did not settle within 0.8s: joint_index={joint}, error={error[joint]:.6f}; no target escalation')
            else:
                self.tracking_status=dict(mode='hold_previous_goal',max_error=float(error.max()),
                    joint_index=int(error.argmax()),holding_seconds=now-self.hold_started)
                return self.last.copy(),contact
        sent = np.clip(sent, self.last-.2, self.last+.2)
        # Demand stays below the unchanged 1.0 tracking trip threshold.
        # Permit the measured breakaway demand without accumulating a larger
        # error, increasing torque, or expanding the 1.5 excursion envelope.
        sent = np.clip(sent, q-self.MAX_DEMAND, q+self.MAX_DEMAND)
        sent = np.clip(sent, self.initial-1.5, self.initial+1.5)
        self.tracking_status=dict(mode='advance',max_error=float(error.max()),
            max_command_gap=float(np.abs(sent-q).max()))
        return sent, contact


class CandidateTrialPolicy:
    def __init__(self, checkpoint, parent, base):
        import torch
        sys.path.insert(0, str(Path(__file__).parent/'training'))
        from infer_tape_e2e import load_candidate
        from infer_tape_temporal import TimestampedTapeInference
        torch.set_num_threads(6)
        self.engine = TimestampedTapeInference.__new__(TimestampedTapeInference)
        self.engine.model, pack = load_candidate(checkpoint, parent_override=parent, base_override=base)
        self.engine.device = 'cpu'
        self.engine.step = pack['step']
        self.engine._feature_cache = {}
        self.state_history = deque(maxlen=128)
        self.camera_history = {'global':deque(maxlen=64),'wrist':deque(maxlen=64)}
        self.engine.warmup()
        self.ready = dict(checkpoint=str(checkpoint), step=pack['step'], variant=pack['variant'],
                          checkpoint_execution_authorized=False,
                          scope='Explicit bounded supervised trial only; no deployment promotion')

    def prepare_observation(self, observation, views):
        self.observe_state(observation['host_sample_monotonic'],observation['native_state'])
        return self.engine.prepare_packets([(role,dict(sequence=observation['camera'][role]['sequence'],
            time=observation['camera'][role]['received_monotonic'],payload=views[role])) for role in ('global','wrist')])

    def observe_state(self, stamp, pose):
        if self.state_history and stamp<=self.state_history[-1][0]:
            if stamp==self.state_history[-1][0]:return
            raise ValueError('Measured state time reversed')
        self.state_history.append((stamp,ProposalGuard.pose(pose).tolist()))

    def observe_camera_frames(self, role, frames):
        """Independent camera receipts, including frames between action ticks."""
        import cv2
        stream=self.camera_history[role]
        added=[]
        for frame in frames:
            if stream and frame.sequence <= stream[-1]['sequence']:
                raise ValueError('Camera history sequence reversed or duplicated')
            if stream and frame.captured_monotonic <= stream[-1]['time']:
                raise ValueError('Camera history time reversed')
            rgb=cv2.cvtColor(frame.frame,cv2.COLOR_BGR2RGB)
            packet=dict(sequence=frame.sequence,time=frame.captured_monotonic,payload=rgb)
            stream.append(packet)
            added.append(dict(sequence=frame.sequence,received_monotonic=frame.captured_monotonic))
        return added

    def history_buffer(self, history, views):
        buffer=TimestampHistoryBuffer()
        anchor=history[-1]['host_sample_monotonic']
        for role in ('global','wrist'):
            packets={}
            for i,obs in enumerate(history):
                stamp=obs['camera'][role]
                packets[stamp['sequence']]=dict(sequence=stamp['sequence'],time=stamp['received_monotonic'],payload=views[role][i])
            for packet in getattr(self,'camera_history',{}).get(role,[]):
                if packet['time'] <= anchor:
                    old=packets.get(packet['sequence'])
                    if old is not None and old['time'] != packet['time']:
                        raise ValueError('Camera receipt changed for same sequence')
                    packets[packet['sequence']]=packet
            for packet in sorted(packets.values(),key=lambda x:x['sequence']):
                if packet['time']<=anchor:
                    buffer.add_camera(role,packet['sequence'],packet['time'],packet['payload'])
        for stamp,pose in self.state_history:
            if stamp<=anchor:buffer.add_state(stamp,pose)
        return buffer

    def predict_observations(self, history, views):
        buffer = self.history_buffer(history,views)
        result = self.engine.predict_buffer(buffer)
        if not result['post_inference_freshness_passed']:
            raise ValueError('Candidate inputs expired during inference: age_s='+
                str(result['oldest_input_age_after_inference_s'])+', inference_s='+str(result['inference_seconds']))
        if result['raw_domain_overshoot_native'] != 0:
            from tape_model_control import LOW, HIGH
            from tape_verified_stop import SIDES, JOINTS
            raw=np.asarray(result['raw_actions'])
            excess=np.maximum(np.maximum(LOW-raw,raw-HIGH),0.)
            step,joint=np.unravel_index(int(np.argmax(excess)),excess.shape)
            raise ValueError('Raw candidate output exceeds domain: '+str(result['raw_domain_overshoot_native'])+
                f'; step={step}, joint={SIDES[joint//6]}/{JOINTS[joint%6]}, raw={raw[step,joint]:.6f}')
        action = result.pop('raw_actions')
        result['raw_actions'] = action.tolist()
        result['domain_correction_max_native'] = 0.
        # Guard and writer must check the actual selected packets, not merely
        # the latest unselected buffer elements.
        plan = result['alignment']
        selected = {'host_sample_monotonic':buffer.states[plan['state_indices'][-1]]['time'], 'camera':{}}
        for role in ('global', 'wrist'):
            packet = buffer.cameras[role][plan['camera_indices'][role][-1]]
            selected['camera'][role] = {'received_monotonic':packet['time'], 'sequence':packet['sequence']}
        from tape_observation_timing import validate_action_freshness
        validate_action_freshness([selected], time.monotonic())
        return action, result, [selected]

    def close(self):
        self.engine._feature_cache.clear()
