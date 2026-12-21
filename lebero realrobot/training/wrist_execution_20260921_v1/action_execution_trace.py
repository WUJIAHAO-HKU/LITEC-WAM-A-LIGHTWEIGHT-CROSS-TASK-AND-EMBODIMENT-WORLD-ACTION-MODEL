"""Pure action/measurement telemetry; never changes a command or opens I/O."""
import numpy as np


def action_comparison(raw_chunk, sent, measured, previous_sent):
    raw=np.asarray(raw_chunk,dtype=float);u=np.asarray(sent,dtype=float)
    q=np.asarray(measured,dtype=float);old=np.asarray(previous_sent,dtype=float)
    if raw.shape!=(8,12) or any(x.shape!=(12,) for x in (u,q,old)):
        raise ValueError('Expected 8x12 prediction and 12-joint states')
    if not all(np.isfinite(x).all() for x in (raw,u,q,old)):
        raise ValueError('Nonfinite trace value')
    correction=u-raw[0]
    return dict(raw_action_chunk=raw.tolist(),sent_goal=u.tolist(),measured_before_command=q.tolist(),
        previous_sent_goal=old.tolist(),controller_correction=correction.tolist(),
        max_controller_correction=float(np.abs(correction).max()),
        previous_goal_tracking_residual=(q-old).tolist(),
        first_prediction_matches_sent=bool(np.array_equal(raw[0],u)),
        world_prediction_scope='Original predicted-action future; not recomputed for controller-corrected command',
        actual_command_conditioned_world_valid=False)


def write_timing(start,completed):
    if not np.isfinite([start,completed]).all() or completed<start:
        raise ValueError('Invalid host write timestamps')
    return dict(write_started_monotonic=float(start),write_completed_monotonic=float(completed),
                host_write_duration_s=float(completed-start),
                delivery_semantics='SDK sync_write returned; not motor acknowledgement or physical completion')
