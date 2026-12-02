"""SO-101 dual-arm adaptation of the existing paper WAM; no robot I/O."""
from __future__ import annotations
import inspect
import sys
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

PAPER = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PAPER / 'src'))
from sparseroute_wam.models.sparse_joint_wam import SparseRouteWAM, ActionFlowHead
from sparseroute_wam.models.embodiment_isolated_wam import LowRankResidualAdapter, NativeActionCodec

JOINTS = ('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')
SIDES = ('left','right')


def normalize(q):
    offset = q.new_tensor([0,0,0,0,0,50] * 2)
    scale = q.new_tensor([100,100,100,100,100,50] * 2)
    return (q-offset)/scale


def denormalize(q):
    return q*q.new_tensor([100,100,100,100,100,50]*2)+q.new_tensor([0,0,0,0,0,50]*2)


def build_backbone(payload):
    accepted = inspect.signature(SparseRouteWAM.__init__).parameters
    core = SparseRouteWAM(**{k:v for k,v in payload['model_config'].items() if k in accepted})
    core.load_compatible_state_dict(payload['model'], strict=True)
    return core


class SO101WAM(nn.Module):
    def __init__(self, backbone, rank=32):
        super().__init__()
        self.backbone = backbone
        self.rank = rank
        self.hidden, self.horizon = backbone.hidden, backbone.horizon
        h = self.hidden
        backbone.requires_grad_(False)
        backbone.eval()
        self.view_adapter = LowRankResidualAdapter(2*h, h, rank)
        self.view_norm = nn.LayerNorm(h)
        self.state_adapter = nn.Sequential(nn.Linear(backbone.context_frames*12, rank*4),
                                           nn.SiLU(), nn.Linear(rank*4,h), nn.LayerNorm(h))
        self.context_adapter = LowRankResidualAdapter(2*h,h,rank)
        self.context_norm = nn.LayerNorm(h)
        self.action_codec = NativeActionCodec(12,16)
        # Fixed isometric identity+zero padding: cannot shrink latent targets to
        # obtain artificially small flow/world loss. Native normalization fixed.
        self.action_codec.requires_grad_(False)
        self.anchor = nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,self.horizon*12))
        nn.init.zeros_(self.anchor[-1].weight)
        nn.init.zeros_(self.anchor[-1].bias)
        self.action_flow = ActionFlowHead(h,self.horizon,16)
        self.action_projection = nn.Sequential(nn.Linear(16,rank*2),nn.SiLU(),nn.Linear(rank*2,h))
        self.world_adapter = LowRankResidualAdapter(h,h,rank)
        self.world_feedback = LowRankResidualAdapter(h,h,rank)
        self.feedback_norm = nn.LayerNorm(h)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        # Single-layer GRU has no dropout, but cuDNN input gradients require train mode.
        self.backbone.temporal.train(mode)
        return self

    def context(self, visual, state):
        b,t,_,h = visual.shape
        flat = visual.reshape(b*t,2*h)
        fused = self.backbone.view_fusion(flat) + self.view_adapter(flat)
        fused = self.view_norm(fused).reshape(b,t,h)
        _, hidden = self.backbone.temporal(fused)
        vision = hidden[-1]
        proprio = self.state_adapter(state.flatten(1))
        return self.context_norm((vision+proprio)/2 + self.context_adapter(torch.cat([vision,proprio],-1)))

    def forward(self, visual, state):
        context = self.context(visual,state)
        current = state[:,-1,None]
        seed_delta = self.anchor(context).reshape(-1,self.horizon,12)
        seed_action = current+seed_delta
        inputs = (context[:,None]+self.action_projection(self.action_codec.encode(seed_action))
                  +self.backbone.step_embedding[None])
        future,routes,balance,_ = self.backbone.dynamics(inputs)
        future = future+self.world_adapter(future)
        innovation = (future-visual[:,-1,0,None]).mean(1)
        conditioned = self.feedback_norm(context+self.world_feedback(innovation))
        anchor_delta = self.anchor(conditioned).reshape(-1,self.horizon,12)
        return {'condition':conditioned,'anchor':current+anchor_delta,
                'seed':seed_action,'future':future,'routes':routes,'balance':balance,
                'current':current}

    def bound_action(self, action):
        mode=getattr(self,'action_bound_mode',None)
        if mode is None:return action
        from bounded_action import MODE,bounded_action
        if mode!=MODE:raise ValueError('Unknown action output parameterization')
        return bounded_action(action)

    def flow_prediction(self, out, steps=8):
        return self.bound_action(self.flow_unbounded_prediction(out,steps))

    def flow_unbounded_prediction(self, out, steps=8):
        # Deterministic deployment starts at zero; training also sees Gaussian noise.
        latent = out['condition'].new_zeros(out['condition'].shape[0],self.horizon,16)
        for step in range(steps):
            tau = latent.new_full((latent.shape[0],),step/steps)
            latent = latent+self.action_flow.velocity(out['condition'],latent,tau)/steps
        return out['current']+self.action_codec.decode(latent)

    def losses(self, out, actions, future, endpoint=False, endpoint_scale=1.0, world_scale=1.0):
        latent = self.action_codec.encode(actions-out['current'])
        losses = {'flow':self.action_flow.training_loss(out['condition'],latent),
                  'anchor':F.mse_loss(out['anchor'],actions),
                  'seed':F.mse_loss(out['seed'],actions),
                  'gripper':F.mse_loss(out['anchor'][...,[5,11]],actions[...,[5,11]]),
                  'world':F.smooth_l1_loss(out['future'],future.detach()),
                  'world_cosine':1-F.cosine_similarity(out['future'],future.detach(),dim=-1).mean()}
        loss = (losses['flow']+3*losses['anchor']+2*losses['gripper']+.2*losses['seed']
                +world_scale*(.4*losses['world']+.1*losses['world_cosine']))
        if endpoint:
            prediction = self.flow_prediction(out)
            losses['endpoint'] = F.mse_loss(prediction,actions)
            losses['endpoint_gripper'] = F.mse_loss(prediction[...,[5,11]],actions[...,[5,11]])
            loss = loss+endpoint_scale*(3*losses['endpoint']+2*losses['endpoint_gripper'])
        losses['total'] = loss
        return losses

    def counts(self):
        return {'total':sum(p.numel() for p in self.parameters()),
                'frozen_backbone':sum(p.numel() for p in self.backbone.parameters()),
                'trainable_so101':sum(p.numel() for p in self.parameters() if p.requires_grad)}
