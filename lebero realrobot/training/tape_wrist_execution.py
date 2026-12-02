"""Offline right-wrist experiment and causal actuator features. No robot I/O."""
import numpy as np
import torch
from torch import nn


class WristResidual(nn.Module):
    def __init__(self,dimension,horizon=8,width=32,max_native=2.):
        super().__init__();self.max_native=max_native
        self.register_buffer('mean',torch.zeros(dimension));self.register_buffer('std',torch.ones(dimension))
        self.head=nn.Sequential(nn.Linear(dimension,width),nn.SiLU(),nn.Linear(width,horizon))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,baseline,features,gate):
        result=baseline.clone()
        correction=torch.tanh(self.head((features-self.mean)/self.std))*self.max_native*gate[:,None]
        result[...,9]=baseline[...,9]+correction/100.
        return result


def actuator_features(states,goals,times,t):
    """q[t] observed before u[t] is written. q[t+1] is a training label ONLY.

    Input u[t] is the proposed/applied goal whose response is being estimated.
    No future goal, state, measured future interval, phase or episode ID enters.
    """
    if t<2:raise ValueError('Need two previous samples')
    q=np.asarray(states);u=np.asarray(goals);ts=np.asarray(times)
    if ts[t]<=ts[t-1] or ts[t-1]<=ts[t-2]:raise ValueError('Invalid historical sample timing')
    dt=np.clip((ts[t]-ts[t-1])/.094,.25,4.)
    return np.stack([u[t]-q[t],u[t-1]-q[t],u[t-2]-q[t],q[t]-q[t-1],
                     q[t-1]-q[t-2],(u[t]-q[t])*dt,np.ones(12)],-1)
