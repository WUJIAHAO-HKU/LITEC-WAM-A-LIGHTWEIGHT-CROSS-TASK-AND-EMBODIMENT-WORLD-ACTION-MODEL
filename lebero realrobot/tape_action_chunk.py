"""Sequential short action prefixes, with separate plan and live-sensor clocks."""
import math
import numpy as np
from tape_observation_timing import validate_action_freshness


class PrefixExpired(ValueError):
    """The old plan expired; this does not imply fresh live sensors failed."""


class ActionPrefix:
    def __init__(self, steps, period=.094):
        if steps not in (1, 2, 4, 8):
            raise ValueError('exec-steps must be 1, 2, 4, or 8')
        self.steps = steps
        self.period = period
        self.clear()

    def clear(self):
        self.actions = None
        self.index = 0
        self.first_at = None
        self.source = None
        self.anchor = None

    @property
    def active(self):
        return self.actions is not None and self.index < self.steps

    @property
    def next_due(self):
        return self.first_at + self.index * self.period if self.active else 0.

    def load(self, actions, source, now, *, anchor=None):
        if self.active:
            raise ValueError('Cannot overwrite an unfinished prefix')
        a = np.asarray(actions, dtype=float)
        low = np.array([-100]*5+[0]+[-100]*5+[0])
        high = np.array([100]*12)
        if a.shape != (8,12) or not np.isfinite(a).all() or np.any(a<low) or np.any(a>high):
            raise ValueError('Invalid action plan')
        validate_action_freshness(source, now)
        anchor = float(source[-1]['host_sample_monotonic'] if anchor is None else anchor)
        if not math.isfinite(anchor) or not 0 <= now-anchor <= .15:
            raise ValueError('Invalid action time anchor')
        self.actions = a.copy()
        self.source = source
        self.first_at = now
        self.anchor = anchor
        self.index = 0

    def review(self, fresh, fresh_anchor, previous_sent, step_limits, *, measured=None,
               fresh_grippers=False):
        """Review a cached slot against a genuinely new prediction, without fusion.

        Compare overlapping plans at the SAME action timestamp (not slot zero
        against slot zero). Separately check whether the candidate actually due
        for delivery reverses the new proposal. A rejected prefix is replaced
        by an unmodified fresh proposal, which still needs full guard admission.
        No interpolation is ever sent to a motor. No extrapolation is allowed.
        With fresh_grippers, finger disagreements are diagnostic only because
        the wrapper replaces both finger trajectories with the fresh proposal.
        """
        a = np.asarray(fresh, dtype=float)
        previous = np.asarray(previous_sent, dtype=float)
        limits = np.asarray(step_limits, dtype=float)
        low = np.array([-100]*5+[0]+[-100]*5+[0])
        if (not self.active or a.shape != (8,12) or previous.shape != (12,)
                or limits.shape != (12,) or not np.isfinite(a).all()
                or not np.isfinite(previous).all() or not np.isfinite(limits).all()
                or np.any(limits <= 0) or np.any(a < low) or np.any(a > 100)
                or not math.isfinite(fresh_anchor) or fresh_anchor <= self.anchor):
            raise ValueError('Invalid fresh-prefix review')
        offset = (fresh_anchor-self.anchor)/self.period
        # In closed-loop gripper mode, NO cached finger target is delivered.
        # Only body joints participate in cache agreement; gripper differences
        # are still logged. Motor/contact/freshness checks remain mandatory.
        checked = np.array([0,1,2,3,4,6,7,8,9,10] if fresh_grippers else list(range(12)))
        reasons = []
        aligned = None
        if offset > 7:
            reasons.append('no_overlapping_action_time')
        else:
            aligned = np.array([np.interp(offset, np.arange(8), self.actions[:,j]) for j in range(12)])
            if np.any(abs(aligned-a[0])[checked] > limits[checked]):
                reasons.append('same_time_prediction_disagreement')
        cached = self.actions[self.index]
        old_delta = cached-previous
        new_delta = a[0]-previous
        previous_goal_reversal = (old_delta*new_delta < 0) & (abs(old_delta) > .25) & (abs(new_delta) > .25)
        if measured is not None:
            q=np.asarray(measured,dtype=float)
            if q.shape!=(12,) or not np.isfinite(q).all() or np.any(q<low) or np.any(q>100):
                raise ValueError('Invalid measured pose for direction review')
            # An unachieved previous target is NOT the physical joint position.
            # This applies to body tracking lag as well as finger contact. Keep
            # previous-goal differences for diagnostics and the independent
            # command-jump guard; evaluate physical opposition from measured q.
            old_delta = cached-q
            new_delta = a[0]-q
        # Ignore only sub-0.25 normalized-unit jitter, not a meaningful new
        # direction. This is a stricter cache veto, never a relaxed motor limit.
        reversal = (old_delta*new_delta < 0) & (abs(old_delta) > .25) & (abs(new_delta) > .25)
        if np.any(reversal[checked]):
            reasons.append('cached_target_opposes_fresh_prediction')
        if np.any(abs(cached-a[0])[checked] > .5*limits[checked]):
            reasons.append('cached_target_differs_from_fresh_prediction')
        return dict(replace_prefix=bool(reasons), reasons=reasons,
                    old_action_anchor=self.anchor, fresh_action_anchor=float(fresh_anchor),
                    aligned_old_slot=float(offset), cached_slot=self.index,
                    same_time_old_target=None if aligned is None else aligned.tolist(),
                    cached_target=cached.tolist(), fresh_target=a[0].tolist(),
                    reversal_joint_indices=np.flatnonzero(reversal).tolist(),
                    veto_reversal_joint_indices=checked[reversal[checked]].tolist(),
                    previous_goal_reversal_joint_indices=np.flatnonzero(previous_goal_reversal).tolist(),
                    body_direction_reference='measured_position' if measured is not None else 'previous_goal_legacy',
                    gripper_direction_reference='measured_position' if measured is not None else 'previous_goal_legacy',
                    gripper_policy='fresh_prediction_then_contact_guard' if fresh_grippers else 'joint_plan',
                    command_blended=False, command_clipped=False)

    def validate(self, live, now):
        if not self.active or not math.isfinite(now):
            raise ValueError('No valid active prefix')
        validate_action_freshness(live, now)
        # Never re-label old prediction inputs as fresh. Later targets have a
        # bounded prediction horizon; live observation freshness stays 150 ms.
        try:
            validate_action_freshness(self.source, now, max_age=.15+self.index*self.period)
        except ValueError as exc:
            raise PrefixExpired(str(exc)) from exc
        lateness = now-self.next_due
        if lateness < -1e-6:
            raise ValueError('Action slot is early; no catch-up burst')
        if lateness > .15:
            raise PrefixExpired('Action slot expired; no catch-up burst')

    def discard_if_expired(self, live, now):
        """Recover ONLY plan expiry. Stale live sensors and bad state still stop."""
        try:
            self.validate(live, now)
        except PrefixExpired as exc:
            reason=str(exc)
            self.clear()
            return reason
        return None

    def selected_chunk(self, live, now):
        self.validate(live, now)
        return self.actions[np.minimum(np.arange(8)+self.index,7)].copy()

    def admit_delivery(self, live, now, *, writes_started):
        """Only recover expiry BEFORE any part of this bimanual write starts."""
        try:
            self.validate(live, now)
        except PrefixExpired as exc:
            if writes_started:
                raise
            reason=str(exc)
            self.clear()
            return reason
        return None

    def commit(self):
        if not self.active:
            raise ValueError('No prefix to advance')
        self.index += 1


def review_cached_prefix(prefix, fresh, anchor, measured, guard, live, clock):
    """Select/cache-veto before writes, including expiry DURING review.

    Live-input errors and invalid fresh predictions are fatal. Only expired or
    contradicted old plans may be replaced. The caller must load and revalidate
    the fresh plan with its ORIGINAL source timestamps before any motor writes.
    """
    validate_action_freshness(live, clock())
    guard.check_body_proposal(fresh, measured)
    review=prefix.review(fresh,anchor,guard.last,guard.step,measured=measured,fresh_grippers=True)
    cached=None
    if not review['replace_prefix']:
        try:
            cached=prefix.selected_chunk(live,clock())
        except PrefixExpired as exc:
            review['replace_prefix']=True
            review['reasons'].append('cached_plan_expired_during_review: '+str(exc))
        if cached is not None:
            # Copy from selected_chunk; never mutate the stored model plan.
            # Body progression remains cached, fingers respond to current
            # observation. This is an explicit hybrid controller command,
            # not an untouched model chunk or a newly predicted world future.
            cached[:,[5,11]]=np.asarray(fresh)[:,[5,11]]
            review['gripper_targets_refreshed']=True
            review['selected_body_source']='cached_prefix'
            review['selected_gripper_source']='fresh_prediction'
            try:
                guard.check_body_proposal(cached,measured)
            except ValueError as exc:
                review['replace_prefix']=True
                review['reasons'].append('cached_proposal_rejected: '+str(exc))
    if review['replace_prefix']:
        prefix.clear()
        return fresh,False,review
    return cached,True,review


def review_prefix_delivery_budget(prefix, fresh_observations, live_observations, now,
                                  *, reserve, trial_deadline=float('inf')):
    """Decide BEFORE contact-state mutation whether old-cache timing is viable.

    Fresh inputs keep their original timestamps. Only an already computed,
    independently admitted fresh model proposal may replace an old prefix.
    This decision does not authorize writes; dispatch_pair rechecks the deadline.
    """
    from tape_delivery import observation_deadline
    if not math.isfinite(now) or not math.isfinite(reserve) or reserve <= 0:
        raise ValueError('Invalid delivery budget')
    if math.isnan(trial_deadline) or trial_deadline <= now:
        raise ValueError('Invalid trial deadline')
    validate_action_freshness(fresh_observations, now)
    validate_action_freshness(live_observations, now)
    fresh_deadline=min(observation_deadline(fresh_observations),
                       observation_deadline(live_observations),trial_deadline)
    cached_deadline=fresh_deadline
    if prefix.active:
        cached_deadline=min(cached_deadline,
            observation_deadline(prefix.source,.15+prefix.index*prefix.period),
            prefix.next_due+.15)
    return dict(cached_deadline=cached_deadline,fresh_deadline=fresh_deadline,
                cached_headroom_s=cached_deadline-now,fresh_headroom_s=fresh_deadline-now,
                required_headroom_s=reserve,
                replace_with_fresh=bool(prefix.active and prefix.index>0 and
                    cached_deadline-now<reserve<=fresh_deadline-now))
