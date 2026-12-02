"""Auxiliary future renderer: current RGB + predicted latent innovation only.

Preserves observed texture through a learned warp and a bounded residual.
Zero-initialized output is exactly frame persistence. Future RGB is a loss
target only; no robot interfaces or retrieval of recorded future frames.
"""
import torch
from torch import nn
import torch.nn.functional as F


class SpatialResidualViewDecoder(nn.Module):
    variant = 'current_rgb_latent_warp_v1'

    def __init__(self, hidden=776, innovation_only=False):
        super().__init__()
        self.hidden = hidden
        self.innovation_only = innovation_only
        if innovation_only:self.variant='innovation_bottleneck_warp_v2'
        self.view = nn.Embedding(2, 16)
        self.condition = nn.Sequential(nn.Linear(2*hidden+17, 128), nn.SiLU(), nn.Linear(128, 64))
        self.encode = nn.Sequential(nn.Conv2d(3,32,5,padding=2),nn.SiLU(),
                                    nn.Conv2d(32,64,4,stride=2,padding=1),nn.SiLU())
        self.mix = nn.Sequential(nn.Conv2d(128,64,3,padding=1),nn.SiLU(),nn.Conv2d(64,32,3,padding=1),nn.SiLU())
        self.output = nn.Conv2d(32,5,3,padding=1)
        nn.init.zeros_(self.output.weight); nn.init.zeros_(self.output.bias)

    def dual(self, features, current, current_features, horizon):
        b, views, _ = features.shape
        if views != 2 or current.shape != (b,2,3,128,128):
            raise ValueError('Expected dual RGB at native 128x128 resolution')
        view = torch.arange(2,device=features.device).repeat(b)
        horizon = torch.as_tensor(horizon,device=features.device,dtype=features.dtype)
        if horizon.ndim == 0:horizon = horizon.expand(b)
        code = torch.cat([current_features.flatten(0,1), (features-current_features).flatten(0,1),
                          self.view(view), horizon[:,None].expand(b,2).reshape(-1,1)/8],-1)
        image = current.flatten(0,1)
        spatial = self.encode(image)
        condition = self.condition(code)[:,:,None,None].expand(-1,-1,*spatial.shape[-2:])
        out = self.output(F.interpolate(self.mix(torch.cat([spatial,condition],1)),size=(128,128),mode='bilinear',align_corners=False))
        if self.innovation_only:
            # A structural bottleneck, not a fabricated ablation: when predicted
            # future equals current latent, warp/residual must be exactly zero.
            # Current-image texture, view identity, and horizon cannot bypass it.
            null_code=code.clone();null_code[:,self.hidden:2*self.hidden]=0
            null_condition=self.condition(null_code)[:,:,None,None].expand_as(condition)
            null_out=self.output(F.interpolate(self.mix(torch.cat([spatial,null_condition],1)),size=(128,128),mode='bilinear',align_corners=False))
            out=out-null_out
        # Normalized displacement up to 16 pixels; no rescaled time axis.
        flow = out[:,:2].tanh() * (32/127)
        axis = torch.linspace(-1,1,128,device=image.device,dtype=image.dtype)
        yy,xx = torch.meshgrid(axis,axis,indexing='ij')
        grid = torch.stack([xx,yy],-1)[None] + flow.permute(0,2,3,1)
        warped = F.grid_sample(image,grid,mode='bilinear',padding_mode='border',align_corners=True)
        prediction = (warped + .5*out[:,2:].tanh()).clamp(-1,1)
        return prediction.reshape(b,2,3,128,128)
