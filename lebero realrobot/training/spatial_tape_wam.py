"""Small spatial observation adapters for the fixed-scene tape policy.

The 47.57M shared core and frozen mean-pooled latent prediction targets remain
unchanged. Two view-specific low-rank adapters expose the 4x4 feature grid only
to the context pathway; no demonstration lookup or future observations at inference.
"""
import torch
from torch import nn
from torch.nn import functional as F

from multitask_wam import MultiTaskWAM


class SpatialTapeWAM(MultiTaskWAM):
    model_variant = 'spatial_tape_v1'

    def __init__(self, backbone, rank=32, tasks=3, spatial_rank=16):
        super().__init__(backbone, rank, tasks)
        self.spatial_rank = spatial_rank
        self.spatial_observation_adapter = nn.ModuleList([
            nn.Sequential(nn.Linear(self.hidden*16, spatial_rank), nn.SiLU(),
                          nn.Linear(spatial_rank, self.hidden)) for _ in range(2)])
        for adapter in self.spatial_observation_adapter:
            nn.init.zeros_(adapter[-1].weight)
            nn.init.zeros_(adapter[-1].bias)

    def forward(self, visual, state, task, world_feedback=True, *, spatial=None):
        if spatial is None or spatial.shape != (*visual.shape, 4, 4):
            raise ValueError('Spatial policy requires observed 4x4 frozen feature grids, never silently fall back')
        if not torch.isfinite(spatial).all():
            raise ValueError('Nonfinite spatial features')
        residual = torch.stack([self.spatial_observation_adapter[i](spatial[:,:,i].flatten(2))
                                for i in range(2)], dim=2)
        context = self.task_context(visual+residual, state, task)
        current = state[:, -1, None]
        seed = current+self.anchor(context).reshape(-1, self.horizon, 12)
        imagined = self.world(visual, state, task, seed, context)
        innovation = (imagined['future'][:,:,0]-visual[:,-1,0,None]).mean(1)
        feedback = self.world_feedback(innovation) if world_feedback else torch.zeros_like(context)
        conditioned = self.feedback_norm(context+feedback)
        return {'condition': conditioned, 'context': context, 'current': current, 'seed': seed,
            'anchor': current+self.anchor(conditioned).reshape(-1,self.horizon,12), **imagined}

    def world(self, visual, state, task, actions, context=None):
        if context is None:
            raise ValueError('Use the context from spatial forward for action-conditioned world prediction')
        return super().world(visual, state, task, actions, context)

    def paired_prediction(self, visual, state, task, *, spatial=None):
        out=self(visual,state,task,spatial=spatial)
        action=self.flow_prediction(out)
        return action,self.world(visual,state,task,action,out['context'])

    def objective(self, visual, state, task, actions, future, next_state, spatial, endpoint=True,domain_peak_weight=0.):
        out = self(visual, state, task, spatial=spatial)
        observed = self.world(visual, state, task, actions, out['context'])
        target = self.action_codec.encode(actions-out['current'])
        losses = {'flow': self.action_flow.training_loss(out['condition'], target),
            'anchor': F.mse_loss(out['anchor'], actions),
            'gripper': F.mse_loss(out['anchor'][...,[5,11]], actions[...,[5,11]]),
            'world': F.mse_loss(observed['future'], future.detach()),
            'state': F.mse_loss(observed['next_state'], next_state.detach())}
        total = losses['flow']+3*losses['anchor']+2*losses['gripper']+20*losses['world']+10*losses['state']
        prediction = self.flow_prediction(out)
        losses['endpoint'] = F.mse_loss(prediction, actions)
        losses['endpoint_gripper'] = F.mse_loss(prediction[...,[5,11]], actions[...,[5,11]])
        losses['first'] = F.mse_loss(prediction[:,0], actions[:,0])
        losses['domain'] = torch.relu(prediction.abs()-1).square().mean()
        if endpoint:
            total = total+30*losses['endpoint']+20*losses['endpoint_gripper']
        losses['total'] = total+30*losses['first']+100*losses['domain']
        if domain_peak_weight:
            from tape_scene_constraints import domain_penalty
            losses['domain_peak']=domain_penalty(prediction,reduction='peak')
            losses['total']=losses['total']+domain_peak_weight*losses['domain_peak']
        return losses
