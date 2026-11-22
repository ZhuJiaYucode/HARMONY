"""Frozen CLIP global-feature baseline; source-only C selection, then refit."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

def fit(x,y,c):
    models=[]
    for k in range(y.shape[1]):
        if len(np.unique(y[:,k]))!=2:
            raise ValueError('Each source-fit class needs positives and negatives')
        models.append(LogisticRegression(C=c,solver='lbfgs',max_iter=1000).fit(x,y[:,k]))
    return models

def scores(models,x):
    return np.column_stack([m.decision_function(x) for m in models])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True,help='NPZ: fit_x/y/ids, held_x/y/ids, test_x/y/ids; normalized frozen CLIP features')
    p.add_argument('--output',required=True)
    a=p.parse_args();d=np.load(a.data,allow_pickle=False)
    for left,right in [('fit','held'),('fit','test'),('held','test')]:
        assert set(d[left+'_ids']).isdisjoint(d[right+'_ids'])
    candidates=[]
    for c in [.01,.1,1.,10.]:
        m=fit(d['fit_x'],d['fit_y'],c)
        ap=average_precision_score(d['held_y'],scores(m,d['held_x']),average='macro')
        candidates.append((float(ap),c))
    best=max(range(len(candidates)),key=lambda i:candidates[i][0])
    c=candidates[best][1]
    models=fit(np.concatenate([d['fit_x'],d['held_x']]),np.concatenate([d['fit_y'],d['held_y']]),c)
    z=scores(models,d['test_x'])
    ap=average_precision_score(d['test_y'],z,average=None)*100
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'probe.npz',coef=np.concatenate([m.coef_ for m in models]),intercept=np.concatenate([m.intercept_ for m in models]),scores=z,test_ids=d['test_ids'])
    (out/'results.json').write_text(json.dumps({'C':c,'source_candidates':candidates,'mAP':float(ap.mean()),'per_class_AP':ap.tolist(),'scope':'cached-feature port; compare to archived protocol before claiming exact historical reproduction'},indent=2))

if __name__=='__main__':main()
