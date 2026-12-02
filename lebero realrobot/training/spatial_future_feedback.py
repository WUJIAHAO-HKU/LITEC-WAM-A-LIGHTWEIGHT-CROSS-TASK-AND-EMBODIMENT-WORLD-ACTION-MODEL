"""Opt-in spatial dynamics -> action feedback. No robot or future-label input."""
import torch
from torch import nn


class SpatialFutureFeedback(nn.Module):
    def __init__(self,parent,channels=32,rank=128,feedback_rank=64):
        super().__init__()
        self.parent=parent.eval()
        self.parent.requires_grad_(False)
        b=parent.base;self.channels=channels;self.horizon=b.horizon
        if not 0<channels<=b.hidden:raise ValueError('Invalid projection channels')
        generator=torch.Generator().manual_seed(930)
        projection=torch.linalg.qr(torch.randn(b.hidden,channels,generator=generator),mode='reduced').Q
        self.register_buffer('projection',projection)
        self.register_buffer('token_scale',torch.ones(2,1,channels))
        token_size=2*16*channels
        self.spatial_dynamics=nn.Sequential(nn.Linear(b.hidden+16+token_size,rank),nn.SiLU(),nn.Linear(rank,token_size))
        nn.init.zeros_(self.spatial_dynamics[-1].weight);nn.init.zeros_(self.spatial_dynamics[-1].bias)
        # No biases: zero predicted spatial change must give EXACTLY zero feedback.
        self.spatial_feedback=nn.Sequential(nn.Linear(3*token_size,feedback_rank,bias=False),nn.SiLU(),nn.Linear(feedback_rank,b.hidden,bias=False))
        nn.init.zeros_(self.spatial_feedback[-1].weight)

    def tokens(self,maps):
        # ... x views x channels x 4 x 4 -> ... x views x 16 x reduced_channels.
        values=maps.flatten(-2).transpose(-1,-2)@self.projection
        return values/self.token_scale

    def forecast(self,context,actions,current_tokens):
        b=self.parent.base
        with torch.no_grad():
            coded=b.action_codec.encode(actions)
            projected=b.action_projection(coded)
            prefix=projected.cumsum(1)/torch.arange(1,self.horizon+1,device=actions.device)[None,:,None]
            features,_,_,_=b.backbone.dynamics(context[:,None]+prefix+b.backbone.step_embedding[None])
        current=current_tokens.flatten(1)[:,None].expand(-1,self.horizon,-1)
        delta=self.spatial_dynamics(torch.cat((features,coded,current),-1)).reshape(-1,self.horizon,2,16,self.channels)
        return current_tokens[:,None]+delta

    def forward(self,visual,state,task,spatial,timing,feedback='on'):
        if feedback not in ('on','off','zero','shuffled'):raise ValueError('Unknown feedback mode')
        with torch.no_grad():
            baseline,out=self.parent(visual,state,task,spatial,timing)
            current=self.tokens(spatial[:,-1])
        future=self.forecast(out['context'],baseline,current)
        delta=future-current[:,None]
        if feedback=='zero':delta=delta*0
        if feedback=='shuffled':delta=delta.roll(1,0)
        if feedback=='off':prediction=baseline
        else:
            descriptor=torch.cat((delta[:,0].flatten(1),delta.mean(1).flatten(1),delta[:,-1].flatten(1)),1)
            residual=.1*torch.tanh(self.spatial_feedback(descriptor))
            residual=residual*(task==1).to(residual)[:,None]
            adjusted=dict(out,condition=out['condition']+residual)
            prediction=self.parent.base.flow_prediction(adjusted)
        return prediction,dict(baseline=baseline,spatial_future=future,current_tokens=current,context=out['context'])

    def adapter_state(self):
        return {k:v for k,v in self.state_dict().items() if not k.startswith('parent.')}

    def freeze_world_train_feedback(self):
        """Stage two: preserve world predictions, restart the feedback at parent parity."""
        self.requires_grad_(False)
        self.spatial_feedback.requires_grad_(True)
        nn.init.zeros_(self.spatial_feedback[-1].weight)
        return self


class LocalVelocityFutureFeedback(SpatialFutureFeedback):
    """Shared local dynamics with observed spatial velocity and legacy-path parity."""
    def __init__(self,parent,channels=32,rank=128,feedback_rank=64):
        super().__init__(parent,channels,rank,feedback_rank)
        self.spatial_conditioner=nn.Sequential(nn.Linear(parent.base.hidden+16,64),nn.SiLU())
        self.position=nn.Parameter(torch.randn(2,16,8)*.01)
        self.velocity_gain=nn.Parameter(torch.zeros(self.horizon))
        self.spatial_dynamics=nn.Sequential(nn.Linear(2*channels+64+8,rank),nn.SiLU(),nn.Linear(rank,channels))
        nn.init.zeros_(self.spatial_dynamics[-1].weight);nn.init.zeros_(self.spatial_dynamics[-1].bias)

    def forecast(self,context,actions,current_tokens,velocity=None):
        b=self.parent.base
        if velocity is None:velocity=torch.zeros_like(current_tokens)
        with torch.no_grad():
            coded=b.action_codec.encode(actions)
            projected=b.action_projection(coded)
            prefix=projected.cumsum(1)/torch.arange(1,self.horizon+1,device=actions.device)[None,:,None]
            features,_,_,_=b.backbone.dynamics(context[:,None]+prefix+b.backbone.step_embedding[None])
        condition=self.spatial_conditioner(torch.cat((features,coded),-1))[:,:,None,None].expand(-1,-1,2,16,-1)
        current=current_tokens[:,None].expand(-1,self.horizon,-1,-1,-1)
        observed_velocity=velocity[:,None].expand_as(current)
        position=self.position[None,None].expand(len(context),self.horizon,-1,-1,-1)
        delta=self.spatial_dynamics(torch.cat((current,observed_velocity,condition,position),-1))
        horizon=torch.arange(1,self.horizon+1,device=actions.device)
        drift=observed_velocity*(horizon*torch.tanh(self.velocity_gain))[None,:,None,None,None]
        return current+drift+delta

    def forward(self,visual,state,task,spatial,timing,feedback='on'):
        if feedback not in ('on','off','zero','shuffled'):raise ValueError('Unknown feedback mode')
        with torch.no_grad():
            baseline,out=self.parent(visual,state,task,spatial,timing)
            history=self.tokens(spatial)
            # Slot separation corrected by actual per-view ages, in reference-period units.
            span=(spatial.shape[1]-1+timing[:,0,[0,3]]-timing[:,-1,[0,3]]).clamp_min(.25)
            velocity=(history[:,-1]-history[:,0])/span[:,:,None,None]
            current=history[:,-1]
        future=self.forecast(out['context'],baseline,current,velocity)
        delta=future-current[:,None]
        if feedback=='zero':delta=delta*0
        if feedback=='shuffled':delta=delta.roll(1,0)
        if feedback=='off':prediction=baseline
        else:
            descriptor=torch.cat((delta[:,0].flatten(1),delta.mean(1).flatten(1),delta[:,-1].flatten(1)),1)
            residual=.1*torch.tanh(self.spatial_feedback(descriptor))
            timing_gate=timing[..., [0,1,3,4,6]].amax((1,2)).clamp(0,1)
            residual=residual*((task==1).to(residual)*timing_gate)[:,None]
            prediction=self.parent.base.flow_prediction(dict(out,condition=out['condition']+residual))
        return prediction,dict(baseline=baseline,spatial_future=future,current_tokens=current,
            context=out['context'],velocity=velocity)


class ActionResidualFutureFeedback(LocalVelocityFutureFeedback):
    """World-conditioned per-joint action residual, without changing the frozen flow head."""
    def __init__(self,parent,channels=32,rank=128,feedback_rank=64):
        super().__init__(parent,channels,rank,feedback_rank)
        self.spatial_feedback=nn.Sequential(nn.Linear(3*2*16*channels,feedback_rank,bias=False),
            nn.SiLU(),nn.Linear(feedback_rank,self.horizon*12,bias=False))
        nn.init.zeros_(self.spatial_feedback[-1].weight)

    @staticmethod
    def descriptor(delta):
        return torch.cat((delta[:,0].flatten(1),delta.mean(1).flatten(1),delta[:,-1].flatten(1)),1)

    def actions_from_descriptor(self,baseline,descriptor,gate):
        residual=.01*torch.tanh(self.spatial_feedback(descriptor)).reshape(-1,self.horizon,12)
        return baseline+residual*gate[:,None,None]

    def forward(self,visual,state,task,spatial,timing,feedback='on'):
        if feedback not in ('on','off','zero','shuffled'):raise ValueError('Unknown feedback mode')
        baseline,out=super().forward(visual,state,task,spatial,timing,feedback='off')
        if feedback=='off':return baseline,out
        delta=out['spatial_future']-out['current_tokens'][:,None]
        if feedback=='zero':delta=delta*0
        if feedback=='shuffled':delta=delta.roll(1,0)
        descriptor=self.descriptor(delta)
        gate=timing[..., [0,1,3,4,6]].amax((1,2)).clamp(0,1)*(task==1).to(baseline)
        return self.actions_from_descriptor(baseline,descriptor,gate),out


class DistinctFutureFeedback(ActionResidualFutureFeedback):
    """Remove the train-set common future direction; retain exact zero-feedback parity."""
    def __init__(self,parent,channels=32,rank=128,feedback_rank=64):
        super().__init__(parent,channels,rank,feedback_rank)
        width=3*2*16*channels
        self.register_buffer('common_direction',torch.zeros(width))
        self.register_buffer('descriptor_scale',torch.ones(width))

    def transform_descriptor(self,descriptor):
        distinct=descriptor-(descriptor@self.common_direction)[:,None]*self.common_direction
        return distinct/self.descriptor_scale

    def actions_from_descriptor(self,baseline,descriptor,gate):
        return super().actions_from_descriptor(baseline,self.transform_descriptor(descriptor),gate)

    @torch.no_grad()
    def fit_descriptor_statistics(self,train_descriptors):
        mean=train_descriptors.mean(0)
        self.common_direction.copy_(mean/mean.norm().clamp_min(1e-8))
        distinct=train_descriptors-(train_descriptors@self.common_direction)[:,None]*self.common_direction
        self.descriptor_scale.copy_(distinct.square().mean(0).sqrt().clamp_min(.001))


class ContextualFutureFeedback(DistinctFutureFeedback):
    """Condition future-to-action correction on the frozen proposed action chunk."""
    def __init__(self,parent,channels=32,rank=128,feedback_rank=64):
        super().__init__(parent,channels,rank,feedback_rank)
        self.spatial_feedback=nn.ModuleList([
            nn.Linear(3*2*16*channels,feedback_rank,bias=False),
            nn.Linear(self.horizon*12,feedback_rank),
            nn.Linear(feedback_rank,self.horizon*12,bias=False)])
        nn.init.zeros_(self.spatial_feedback[-1].weight)

    def actions_from_descriptor(self,baseline,descriptor,gate):
        future=torch.tanh(self.spatial_feedback[0](self.transform_descriptor(descriptor)))
        context=torch.sigmoid(self.spatial_feedback[1](baseline.detach().flatten(1)))
        residual=.01*torch.tanh(self.spatial_feedback[2](future*context)).reshape(-1,self.horizon,12)
        return baseline+residual*gate[:,None,None]


class SceneContextFutureFeedback(ContextualFutureFeedback):
    """Keep current spatial/state reference when interpreting predicted future changes."""
    needs_scene_context=True

    def __init__(self,parent,channels=32,rank=128,feedback_rank=64):
        super().__init__(parent,channels,rank,feedback_rank)
        size=2*16*channels
        self.register_buffer('observation_scale',torch.ones(size+12))
        self.spatial_feedback[1]=nn.Linear(size+12+self.horizon*12,feedback_rank)

    @staticmethod
    def scene_observation(current_tokens,state):
        return torch.cat((current_tokens.flatten(1),state[:,-1]),1)

    @torch.no_grad()
    def fit_observation_statistics(self,observations):
        self.observation_scale[:-12].copy_(observations[:,:-12].square().mean(0).sqrt().clamp_min(.001))

    def actions_from_descriptor(self,baseline,descriptor,gate,observation=None):
        if observation is None:raise ValueError('Scene context is required; cannot silently use a different interface')
        future=torch.tanh(self.spatial_feedback[0](self.transform_descriptor(descriptor)))
        context_input=torch.cat((observation/self.observation_scale,baseline.detach().flatten(1)),1)
        context=torch.sigmoid(self.spatial_feedback[1](context_input))
        residual=.01*torch.tanh(self.spatial_feedback[2](future*context)).reshape(-1,self.horizon,12)
        return baseline+residual*gate[:,None,None]

    def forward(self,visual,state,task,spatial,timing,feedback='on'):
        if feedback not in ('on','off','zero','shuffled'):raise ValueError('Unknown feedback mode')
        baseline,out=LocalVelocityFutureFeedback.forward(self,visual,state,task,spatial,timing,feedback='off')
        if feedback=='off':return baseline,out
        delta=out['spatial_future']-out['current_tokens'][:,None]
        if feedback=='zero':delta=delta*0
        if feedback=='shuffled':delta=delta.roll(1,0)
        gate=timing[...,[0,1,3,4,6]].amax((1,2)).clamp(0,1)*(task==1).to(baseline)
        observation=self.scene_observation(out['current_tokens'],state)
        return self.actions_from_descriptor(baseline,self.descriptor(delta),gate,observation),out
