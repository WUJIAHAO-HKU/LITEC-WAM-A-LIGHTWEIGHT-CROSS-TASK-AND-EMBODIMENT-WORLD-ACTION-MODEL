"""Camera-only RGB variations, held constant through a history and its future.

These are virtual image-plane shifts, not demonstrations of new object poses.
No mirroring, view swapping, invented actions, or hardware access.
"""
import cv2
import numpy as np


def view(*, gain=1., gamma=1., contrast=1., dx=0, dy=0, warmth=0., gradient=0.):
    return dict(gain=gain, gamma=gamma, contrast=contrast, dx=dx, dy=dy,
                warmth=warmth, gradient=gradient)


def variants():
    result=[]
    def add(name, split, global_view=None, wrist_view=None):
        result.append(dict(name=name, split=split, global_view=global_view or view(),
                           wrist_view=wrist_view or view()))
    for role in ('global_view','wrist_view'):
        for name, spec in [('dark',view(gain=.8)),('bright',view(gain=1.2)),
                           ('gamma_dark',view(gamma=1.25)),('gamma_light',view(gamma=.8))]:
            add(role+'_'+name,'train',**{role:spec})
    for dx,dy in [(-8,-1),(-4,0),(4,0),(8,1),(0,-2),(0,2)]:
        add(f'global_shift_{dx}_{dy}','train',view(dx=dx,dy=dy))
    for sign in (-1,1):
        add(f'wrist_colour_{sign}','train',wrist_view=view(warmth=.07*sign,contrast=1+.12*sign))
        add(f'global_colour_{sign}','train',view(warmth=.06*sign,gradient=.15*sign))
    for k,dx in enumerate((-8,-4,0,4,8,0)):
        sign=1 if k%2 else -1
        add(f'mixed_{k}','train',view(dx=dx,dy=sign,gain=1+.12*sign,gamma=1-.12*sign),
            view(dx=sign,gain=1-.2*sign,contrast=1+.1*sign,gradient=.12*sign))
    for k,dx in enumerate((-7,-3,0,3,7,0)):
        sign=1 if k%2 else -1
        add(f'dev_unseen_combination_{k}','dev',
            view(dx=dx,dy=-sign,gain=1+.09*sign,gamma=1-.07*sign,gradient=.08*sign),
            view(gain=1-.16*sign,gamma=1+.08*sign,contrast=1+.07*sign,warmth=.035*sign))
    return result


VARIANTS=variants()


def transform(rgb, spec):
    if rgb.shape!=(64,64,3) or rgb.dtype!=np.uint8:
        raise ValueError('Expected 64x64 uint8 RGB')
    if set(spec)!=set(view()) or not all(np.isfinite(v) for v in spec.values()):
        raise ValueError('Invalid transform fields')
    dx,dy=spec['dx'],spec['dy']
    if not isinstance(dx,int) or not isinstance(dy,int) or abs(dx)>8 or abs(dy)>2:
        raise ValueError('Camera shift outside reviewed envelope')
    if not (.75<=spec['gain']<=1.25 and .75<=spec['gamma']<=1.3 and .8<=spec['contrast']<=1.2
            and abs(spec['warmth'])<=.1 and abs(spec['gradient'])<=.2):
        raise ValueError('Photometric transform outside reviewed envelope')
    im=rgb
    if dx or dy:
        im=cv2.warpAffine(im,np.float32([[1,0,dx],[0,1,dy]]),(64,64),
                         flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE)
    x=im.astype(np.float32)/255
    x=(x**spec['gamma']-.5)*spec['contrast']+.5
    x*=spec['gain']*np.array([1+spec['warmth'],1,1-spec['warmth']],np.float32)
    x*=1+spec['gradient']*np.linspace(-1,1,64,dtype=np.float32)[None,:,None]
    return np.rint(np.clip(x,0,1)*255).astype(np.uint8)
