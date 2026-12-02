"""Deterministic demonstrated-data plateau detection, not task-success evidence."""
import copy
import math


class ConvergenceTracker:
    def __init__(self,window=8,state=None):
        if window<4:raise ValueError('Use at least four independent evaluations')
        self.window=window;self.history=[];self.reductions=0;self.converged=False;self.last_step=-1
        if state is not None:
            if state['schema']!='tape_fit_plateau_v1' or state['window']!=window:
                raise ValueError('Convergence protocol changed on resume')
            self.history=copy.deepcopy(state['history']);self.reductions=state['reductions']
            self.converged=state['converged'];self.last_step=state['last_step']

    def state_dict(self):
        return copy.deepcopy(dict(schema='tape_fit_plateau_v1',window=self.window,history=self.history,
            reductions=self.reductions,converged=self.converged,last_step=self.last_step))

    def observe(self,row):
        step=row['step']
        if step<=self.last_step:return {'action':'duplicate_evaluation_ignored'}
        values={};tolerances={}
        for episode,metrics in sorted(row['metrics'].items()):
            for key in ('first_mae','gripper_mae','moving_window_mae','world_latent_mse','next_state_mse'):
                value=float(metrics[key])
                if not math.isfinite(value) or value<0:raise ValueError('Invalid convergence metric')
                name=episode+'/'+key;values[name]=value
                tolerances[name]=1e-6 if key=='world_latent_mse' else 1e-7 if key=='next_state_mse' else .002
        if not values:raise ValueError('No demonstrated-data metrics')
        if self.history and set(values)!=set(self.history[-1]['values']):raise ValueError('Episode/metric set changed')
        self.last_step=step;self.history.append({'step':step,'values':values})
        self.history=self.history[-self.window:]
        if len(self.history)<self.window:return {'action':'continue','evaluations':len(self.history)}
        ratios={}
        for key in values:
            series=[h['values'][key] for h in self.history]
            # Every episode and objective must settle; an improving mean cannot
            # hide one worsening demonstration or a still-changing world loss.
            tolerance=max(tolerances[key],.005*sum(series)/len(series))
            ratios[key]=(max(series)-min(series))/tolerance
        result={'action':'continue','max_spread_tolerance_ratio':max(ratios.values()),
            'worst_metric':max(ratios,key=ratios.get),'window_start_step':self.history[0]['step'],
            'window_end_step':step,'reductions':self.reductions}
        if max(ratios.values())<=1:
            if self.reductions<2:
                self.reductions+=1;self.history=[];result['action']='reduce_lr'
                result['reductions']=self.reductions
            else:
                self.converged=True;result['action']='demonstrated_fit_converged'
        return result
