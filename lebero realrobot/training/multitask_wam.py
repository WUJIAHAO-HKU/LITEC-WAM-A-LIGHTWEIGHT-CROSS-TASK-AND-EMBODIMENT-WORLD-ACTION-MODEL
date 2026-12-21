"""Three-task policy and action-conditioned dual-view dynamics, without robot I/O."""
import torch
from torch import nn
import torch.nn.functional as F
from so101_wam import SO101WAM, LowRankResidualAdapter


class MultiTaskWAM(SO101WAM):
    def __init__(self,backbone,rank=32,tasks=3):
        super().__init__(backbone,rank)
        h=self.hidden
        self.tasks=tasks
        self.task_embedding=nn.Embedding(tasks,h)
        nn.init.normal_(self.task_embedding.weight,std=.01)
        self.world_adapter.requires_grad_(False)  # obsolete single-view output, kept for explicit accounting
        self.world_delta=LowRankResidualAdapter(3*h+16,2*h,rank)
        self.state_delta=nn.Sequential(nn.Linear(h+24,128),nn.SiLU(),nn.Linear(128,12))
        nn.init.zeros_(self.state_delta[-1].weight)
        nn.init.zeros_(self.state_delta[-1].bias)

    def task_context(self,visual,state,task):
        return self.context_norm(super().context(visual,state)+self.task_embedding(task))

    def world(self,visual,state,task,actions,context=None):
        """At horizon k only action prefix <= k is visible. No future RGB/state input."""
        if context is None:
            context=self.task_context(visual,state,task)
        coded=self.action_codec.encode(actions)
        projected=self.action_projection(coded)
        prefix=projected.cumsum(1)/torch.arange(1,self.horizon+1,device=actions.device)[None,:,None]
        inputs=context[:,None]+prefix+self.backbone.step_embedding[None]
        dynamics,routes,balance,_=self.backbone.dynamics(inputs)
        latest=visual[:,-1].flatten(1)[:,None].expand(-1,self.horizon,-1)
        delta=self.world_delta(torch.cat([dynamics,latest,coded],-1)).reshape(-1,self.horizon,2,self.hidden)
        future=visual[:,-1,None]+delta
        actual=state[:,-1,None].expand_as(actions)
        next_state=actions+self.state_delta(torch.cat([dynamics,actual,actions],-1))
        return {'future':future,'next_state':next_state,'routes':routes,'balance':balance}

    def forward(self,visual,state,task,world_feedback=True):
        context=self.task_context(visual,state,task)
        current=state[:,-1,None]
        seed=current+self.anchor(context).reshape(-1,self.horizon,12)
        imagined=self.world(visual,state,task,seed,context)
        innovation=(imagined['future'][:,:,0]-visual[:,-1,0,None]).mean(1)
        feedback=self.world_feedback(innovation) if world_feedback else torch.zeros_like(context)
        conditioned=self.feedback_norm(context+feedback)
        return {'condition':conditioned,'context':context,'current':current,'seed':seed,
                'anchor':current+self.anchor(conditioned).reshape(-1,self.horizon,12),**imagined}

    def paired_prediction(self,visual,state,task):
        policy=self(visual,state,task)
        action=self.flow_prediction(policy)
        # Critical: generate the future again using EXACTLY the emitted actions.
        return action,self.world(visual,state,task,action,policy['context'])

    def objective(self,visual,state,task,actions,future,next_state,endpoint=True):
        out=self(visual,state,task)
        target=self.action_codec.encode(actions-out['current'])
        observed=self.world(visual,state,task,actions,out['context'])
        components={'flow':self.action_flow.training_loss(out['condition'],target),
                    'anchor':F.mse_loss(out['anchor'],actions),
                    'gripper':F.mse_loss(out['anchor'][...,[5,11]],actions[...,[5,11]]),
                    'world':F.mse_loss(observed['future'],future.detach()),
                    'state':F.mse_loss(observed['next_state'],next_state.detach())}
        loss=components['flow']+3*components['anchor']+2*components['gripper']+20*components['world']+10*components['state']
        if endpoint:
            prediction=self.flow_prediction(out)
            components['endpoint']=F.mse_loss(prediction,actions)
            components['endpoint_gripper']=F.mse_loss(prediction[...,[5,11]],actions[...,[5,11]])
            loss=loss+30*components['endpoint']+20*components['endpoint_gripper']
        components['total']=loss
        return components


class ViewDecoder(nn.Module):
    """Auxiliary 128px renderer. Not used to inflate deployment-policy parameter claims."""
    def __init__(self,hidden=776):
        super().__init__()
        self.view_embedding=nn.Embedding(2,hidden)
        self.project=nn.Linear(hidden,128*4*4)
        self.net=nn.Sequential(
            nn.ConvTranspose2d(128,96,4,2,1),nn.GroupNorm(8,96),nn.SiLU(),
            nn.ConvTranspose2d(96,64,4,2,1),nn.GroupNorm(8,64),nn.SiLU(),
            nn.ConvTranspose2d(64,32,4,2,1),nn.GroupNorm(8,32),nn.SiLU(),
            nn.ConvTranspose2d(32,16,4,2,1),nn.GroupNorm(4,16),nn.SiLU(),
            nn.ConvTranspose2d(16,3,4,2,1),nn.Tanh())

    def forward(self,features,view):
        return self.net(self.project(features+self.view_embedding(view)).reshape(-1,128,4,4))

    def dual(self,features):
        shape=features.shape[:-2]
        flattened=features.reshape(-1,2,features.shape[-1])
        view=torch.arange(2,device=features.device)[None].expand(len(flattened),-1).reshape(-1)
        return self(flattened.reshape(-1,features.shape[-1]),view).reshape(*shape,2,3,128,128)
