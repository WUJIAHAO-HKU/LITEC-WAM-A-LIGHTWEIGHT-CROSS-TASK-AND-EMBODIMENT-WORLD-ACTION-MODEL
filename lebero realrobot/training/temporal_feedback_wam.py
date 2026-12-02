"""Candidate interface preserving both views and all eight predicted future slots."""
import torch
from torch import nn
from multitask_wam import MultiTaskWAM


class TemporalFeedbackWAM(MultiTaskWAM):
    def __init__(self,backbone,rank=32,tasks=3):
        super().__init__(backbone,rank,tasks)
        self.future_sequence_feedback=nn.Sequential(
            nn.Linear(self.horizon*2*self.hidden,64),nn.SiLU(),nn.Linear(64,self.hidden))
        nn.init.zeros_(self.future_sequence_feedback[-1].weight)
        nn.init.zeros_(self.future_sequence_feedback[-1].bias)

    def condition_from_future(self,context,visual,future,enabled=True):
        innovation=future-visual[:,-1,None]
        if enabled:
            feedback=self.world_feedback(innovation[:,:,0].mean(1))
            feedback=feedback+self.future_sequence_feedback(innovation.flatten(1))
        else:feedback=torch.zeros_like(context)
        return self.feedback_norm(context+feedback)

    def forward(self,visual,state,task,world_feedback=True):
        context=self.task_context(visual,state,task)
        current=state[:,-1,None]
        seed=current+self.anchor(context).reshape(-1,self.horizon,12)
        imagined=self.world(visual,state,task,seed,context)
        condition=self.condition_from_future(context,visual,imagined['future'],world_feedback)
        return {'condition':condition,'context':context,'current':current,'seed':seed,
                'anchor':current+self.anchor(condition).reshape(-1,self.horizon,12),**imagined}
