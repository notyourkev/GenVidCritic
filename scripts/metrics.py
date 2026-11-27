"""Fixed descriptive train/validation metrics; no bootstrap or model selection."""
import math
import numpy as np
from collections import defaultdict

def average_ranks(values):
    order=np.argsort(values,kind='stable');sorted_values=values[order]
    ranks=np.empty(len(values),dtype=float);start=0
    for end in range(1,len(values)+1):
        if end==len(values) or sorted_values[end]!=sorted_values[start]:
            ranks[order[start:end]]=(start+1+end)/2.0;start=end
    return ranks


def pearson(x,y):return float(np.corrcoef(x,y)[0,1])


def spearman(x,y):return pearson(average_ranks(x),average_ranks(y))

DIMENSIONS = ['Cin','Pur','Mot','Phy']


def summarize(rows, predictions, k=5.0):
    y = np.asarray([r['scores'] for r in rows], dtype=float)
    p = np.asarray(predictions, dtype=float)
    assert p.shape == y.shape and np.isfinite(p).all()
    groups = defaultdict(list)
    for i, row in enumerate(rows):groups[row['prompt_uid']].append(i)
    out = {'videos':len(rows), 'prompts':len(groups), 'dimensions':{}}
    for j, name in enumerate(DIMENSIONS):
        e = p[:,j]-y[:,j]
        def correlation(fn):
            if np.ptp(p[:,j]) < 1e-10 or np.ptp(y[:,j]) < 1e-10:return None
            v=float(fn(y[:,j],p[:,j]))
            return v if math.isfinite(v) else None
        d={'mae':float(np.abs(e).mean()), 'rmse':float(np.sqrt((e*e).mean())),
           'srcc':correlation(spearman),'pearson':correlation(pearson),
           'prediction_mean':float(p[:,j].mean()),'prediction_std':float(p[:,j].std()),
           'target_mean':float(y[:,j].mean()),'target_std':float(y[:,j].std()),
           'target_support_1_to_5':[int((y[:,j]==v).sum()) for v in range(1,6)],
           'rounded_grade_accuracy':float((np.clip(np.rint(p[:,j]),1,5)==y[:,j]).mean()),
           'mae_by_grade':{str(v):float(np.abs(e[y[:,j]==v]).mean()) if (y[:,j]==v).any() else None for v in range(1,6)}}
        deltas=[];target_deltas=[]
        for indices in groups.values():
            if len(indices)<2:continue
            a,b=np.triu_indices(len(indices),1);ix=np.asarray(indices)
            deltas.extend((p[ix[a],j]-p[ix[b],j]).tolist())
            target_deltas.extend((y[ix[a],j]-y[ix[b],j]).tolist())
        delta=np.asarray(deltas);td=np.asarray(target_deltas);s=np.sign(td);mask=s!=0
        sigmoid=lambda z:np.exp(-np.logaddexp(0,-z))
        pa=sigmoid(delta-math.log(k));pb=sigmoid(-delta-math.log(k));pt=1-pa-pb
        probs=np.stack([pa,pb,pt],axis=1)
        cls=np.where(s>0,0,np.where(s<0,1,2))
        tie=s==0
        signed=delta[mask]*s[mask]
        d.update({'pairs':len(delta),'non_tied_pairs':int(mask.sum()),'tied_pairs':int(tie.sum()),
            'pair_accuracy_non_ties':float(((signed>1e-8).astype(float)+.5*(np.abs(signed)<=1e-8)).mean()) if mask.any() else None,
            'pair_accuracy_gap_ge_2':float(((delta[np.abs(td)>=2]*s[np.abs(td)>=2]>1e-8).astype(float)+.5*(np.abs(delta[np.abs(td)>=2])<=1e-8)).mean()) if (np.abs(td)>=2).any() else None,
            'btt_three_way_accuracy':float((probs.argmax(1)==cls).mean()),
            'btt_tie_recall':float((probs[tie].argmax(1)==2).mean()) if tie.any() else None,
            'btt_nll':float(-np.log(np.maximum(probs[np.arange(len(cls)),cls],1e-15)).mean()),
            'tie_absolute_score_gap':float(np.abs(delta[tie]).mean()) if tie.any() else None,
            'prediction_outside_1_to_5':int(((p[:,j]<1)|(p[:,j]>5)).sum())})
        out['dimensions'][name]=d
    out['macro_mae']=float(np.mean([d['mae'] for d in out['dimensions'].values()]))
    out['macro_rmse']=float(np.mean([d['rmse'] for d in out['dimensions'].values()]))
    valid=[d['pair_accuracy_non_ties'] for d in out['dimensions'].values() if d['pair_accuracy_non_ties'] is not None]
    out['macro_pair_accuracy_non_ties']=float(np.mean(valid)) if valid else None
    return out
