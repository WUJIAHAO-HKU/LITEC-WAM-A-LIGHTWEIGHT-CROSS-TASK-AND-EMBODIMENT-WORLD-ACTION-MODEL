"""Observed context and physical-domain regularization, never action model-generated labels."""
import torch


def scene_constraint_scores(prediction,state,*,margin_native,motion_limits=None,motion_fraction=.9):
    """Rank calibration inputs only; these scores are not action labels."""
    if prediction.ndim!=3 or prediction.shape[-1]!=12 or state.ndim!=3 or state.shape[0]!=len(prediction) or state.shape[-1]!=12:
        raise ValueError('Expected matching BxHx12 actions and BxCx12 states')
    if not 0<=margin_native<=5 or not 0<motion_fraction<=1:
        raise ValueError('Invalid constraint parameters')
    if not torch.isfinite(prediction).all() or not torch.isfinite(state).all():
        raise ValueError('Nonfinite calibration inputs')
    scale=prediction.new_tensor([100]*5+[50]+[100]*5+[50])
    score=torch.relu(prediction.abs()-(1-margin_native/scale)).square().amax((1,2))
    if motion_limits is not None:
        movements={'first':(prediction[:,0]-state[:,-1]).abs()*scale,
                   'step':prediction.diff(dim=1).abs().amax(1)*scale,
                   'chunk':(prediction-state[:,-1,None]).abs().amax(1)*scale}
        for key,value in movements.items():
            limit=motion_limits[key].to(prediction)
            score=score+torch.relu((value-motion_fraction*limit)/scale).square().amax(1)
    return score


def domain_penalty(prediction,reduction='mean',margin_native=0.):
    if not torch.isfinite(prediction).all():raise ValueError('Nonfinite scene prediction')
    if reduction not in ('mean','peak') or not 0<=margin_native<=5:
        raise ValueError('Invalid domain penalty configuration')
    boundary=1.
    if margin_native:
        if prediction.ndim!=3 or prediction.shape[-1]!=12:raise ValueError('Native margin requires BxHx12')
        scale=prediction.new_tensor([100]*5+[50]+[100]*5+[50])
        boundary=1-margin_native/scale
    penalty=torch.relu(prediction.abs()-boundary).square()
    if reduction=='peak':
        if prediction.ndim!=3 or prediction.shape[-1]!=12:raise ValueError('Peak penalty requires BxHx12')
        return penalty.amax((1,2)).mean()
    return penalty.mean()


class UnlabelledSceneConstraints:
    def __init__(self,path,*,reduction='mean',margin_native=0.):
        value=torch.load(path,map_location='cpu',weights_only=False)
        if value['schema']!='tape_unlabelled_feasibility_v1' or value['has_action_labels'] is not False:
            raise ValueError('Wrong unlabelled scene contract')
        if any(k in value for k in ('actions','target_actions','future')):
            raise ValueError('No model-generated actions or future labels allowed here')
        self.v=value['visual'].cuda();self.sp=value['spatial'].cuda().float();self.s=value['state'].cuda()
        self.task=torch.full((len(self.s),),value['task_id'],device='cuda',dtype=torch.long)
        self.provenance=value['provenance']
        self.reduction=reduction;self.margin_native=margin_native

    def prediction(self,model):
        out=model(self.v,self.s,self.task,spatial=self.sp)
        return model.flow_prediction(out)

    def loss(self,model):return domain_penalty(self.prediction(model),self.reduction,self.margin_native)

    @torch.no_grad()
    def evaluate(self,model):
        prediction=self.prediction(model)
        scale=prediction.new_tensor([100]*5+[50]+[100]*5+[50])
        over=torch.relu(prediction.abs()-1)*scale
        maximum=over.amax((1,2))
        return {'scope':'unlabelled calibration inputs, NOT held-out task success',
            'samples':len(self.s),'domain_rejected_chunks':int((maximum>2).sum()),
            'domain_violating_chunks':int((maximum>0).sum()),
            'max_domain_overshoot_native':float(maximum.max()),
            'mean_domain_overshoot_native':float(maximum.mean()),
            'max_first_delta_native':float(((prediction[:,0]-self.s[:,-1])*scale).abs().max())}
