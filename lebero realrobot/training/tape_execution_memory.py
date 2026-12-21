"""Causal execution-history encoder. Does not issue or authorize commands."""
import torch
from torch import nn


def history_features(visual, state, previous_goal, intervals):
    if visual.ndim != 4 or visual.shape[2] != 2:
        raise ValueError('Expected [batch,time,2,hidden] visual means')
    if state.shape != (*visual.shape[:2],12) or previous_goal.shape != state.shape:
        raise ValueError('Expected paired measured pose and previously delivered goal')
    if intervals.shape != (*visual.shape[:2],1):
        raise ValueError('Expected explicit per-observation intervals')
    if not all(torch.isfinite(v).all() for v in (visual,state,previous_goal,intervals)):
        raise ValueError('Nonfinite memory input')
    if (intervals<0).any() or (intervals>1).any():
        raise ValueError('Unsupported observation gap; history must be reset and requalified')
    # Previous goal is strictly historical, never the target being supervised.
    return torch.cat((visual.flatten(2),state,previous_goal-state,intervals),-1)


class ExecutionMemory(nn.Module):
    def __init__(self, visual_hidden, width=64):
        super().__init__()
        self.visual_hidden=visual_hidden; self.width=width
        self.input=nn.Sequential(nn.Linear(2*visual_hidden+25,width),nn.Tanh())
        self.recurrent=nn.GRU(width,width,batch_first=True)
        self.output=nn.Linear(width,visual_hidden)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self, features, hidden=None):
        if features.ndim!=3 or features.shape[-1]!=2*self.visual_hidden+25 or not torch.isfinite(features).all():
            raise ValueError('Invalid causal history features')
        if hidden is not None and (hidden.shape!=(1,features.shape[0],self.width) or not torch.isfinite(hidden).all()):
            raise ValueError('Invalid persistent memory state')
        values,hidden=self.recurrent(self.input(features),hidden)
        return self.output(values),hidden


def shifted_goals(measured, recorded_goals):
    """First input is the measured initial pose; current/future labels excluded."""
    if measured.shape!=recorded_goals.shape or measured.ndim!=2 or measured.shape[-1]!=12:
        raise ValueError('Expected one episode of measured poses and recorded commands')
    return torch.cat((measured[:1],recorded_goals[:-1]),0)
