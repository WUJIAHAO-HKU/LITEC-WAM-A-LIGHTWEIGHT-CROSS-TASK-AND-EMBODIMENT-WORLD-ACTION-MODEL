"""Same-weight, opt-in action-conditioned future feedback. No robot I/O.

Only model proposals enter the autonomous candidate. The optional final world
recomputation describes the returned action, not the preliminary seed. A finite
refinement is not a fixed-point solver or a guarantee of task correctness.
"""
import torch


def action_from_forecast(policy,visual,out,forecast,gain=1.):
    if not 0<=gain<=1:raise ValueError('Feedback gain must lie in [0,1]')
    base=policy.base
    old=(out['future'][:,:,0]-visual[:,-1,0,None]).mean(1)
    new=(forecast['future'][:,:,0]-visual[:,-1,0,None]).mean(1)
    conditioned=base.feedback_norm(out['context']+base.world_feedback(old+gain*(new-old)))
    changed={**out,'condition':conditioned}
    return base.flow_prediction(changed)


def refine_proposal(policy,visual,state,task,spatial,timing,*,gain=1.,paired_forecast=False):
    first,out=policy(visual,state,task,spatial,timing)
    forecast=policy.base.world(visual,state,task,first,out['context'])
    refined=action_from_forecast(policy,visual,out,forecast,gain)
    final_world=policy.base.world(visual,state,task,refined,out['context']) if paired_forecast else None
    return refined,dict(initial_action=first,feedback_world=forecast,paired_world=final_world,
        feedback_action=first,final_action=refined,context=out['context'],
        robot_commands_sent=False,execution_authorized=False,
        scope='Future conditioned on proposed actions; NOT controller-corrected or physically executed commands')
