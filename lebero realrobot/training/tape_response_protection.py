"""Protect finite clean-image responses while learning new visual variations.

Only the first linear weights may change. If Q spans all protected input rows,
delta_W @ Q = 0 preserves that layer's responses on those rows. This protects
the supplied finite observations, NOT unseen images or real-world success.
"""
import torch


def orthonormal_span(rows):
    if rows.ndim!=2 or rows.shape[0]>=rows.shape[1] or not torch.isfinite(rows).all():
        raise ValueError('Finite undercomplete input rows required')
    q,_=torch.linalg.qr(rows.T.contiguous(),mode='reduced')
    relative=(rows-(rows@q)@q.T).norm()/rows.norm().clamp_min(1e-12)
    if float(relative)>2e-5:raise ValueError('Unreliable protected response span')
    return q,float(relative)


def remove_protected_component(matrix,basis):
    if matrix.ndim!=2 or matrix.shape[1]!=basis.shape[0]:raise ValueError('Projection dimension mismatch')
    result=matrix
    # A second pass removes accumulated float32 projection error.
    for _ in range(2):result=result-(result@basis)@basis.T
    return result


class ResponseProtector:
    def __init__(self,adapters,clean_maps,scene_paths=(),max_relative_change=.5):
        if not 0<max_relative_change<=2:raise ValueError('Invalid parameter-space trust region')
        self.max_relative_change=max_relative_change
        self.weights=[a[0].weight for a in adapters]
        self.original=[w.detach().clone() for w in self.weights]
        extras=[]
        for path in scene_paths:
            payload=torch.load(path,map_location='cpu',weights_only=False)
            if payload['schema']!='tape_unlabelled_feasibility_v1' or payload['has_action_labels'] is not False:
                raise ValueError('Unexpected protected scene format')
            extras.append(payload['spatial'].flatten(0,1).to(self.weights[0].device))
        self.bases=[];self.reports=[]
        for view in range(len(adapters)):
            rows=torch.cat([m[:,view].flatten(1).float() for m in [*clean_maps,*extras]])
            basis,residual=orthonormal_span(rows)
            self.bases.append(basis)
            self.reports.append(dict(view=view,protected_frames=len(rows),input_dimensions=rows.shape[1],
                                     span_columns=basis.shape[1],reconstruction_relative_error=residual))
            del rows

    def gradients(self,gradients):
        if len(gradients)!=len(self.bases):raise ValueError('Train only one first-layer weight per camera')
        return [None if g is None else remove_protected_component(g,q) for g,q in zip(gradients,self.bases)]

    @torch.no_grad()
    def restore(self):
        report={}
        for view,(weight,base,q) in enumerate(zip(self.weights,self.original,self.bases)):
            delta=remove_protected_component(weight-base,q)
            # Row-wise norm cap preserves the same null-space constraint.
            cap=self.max_relative_change*base.norm(dim=1,keepdim=True).clamp_min(1e-12)
            delta*=torch.clamp(cap/delta.norm(dim=1,keepdim=True).clamp_min(1e-12),max=1.)
            weight.copy_(base+delta)
            report[f'view_{view}_relative_weight_change']=float((weight-base).norm()/base.norm())
            report[f'view_{view}_rows_near_update_cap']=int(((weight-base).norm(dim=1)>=.99*cap[:,0]).sum())
            report[f'view_{view}_protected_projection_residual']=float(((weight-base)@q).abs().max())
        return report
