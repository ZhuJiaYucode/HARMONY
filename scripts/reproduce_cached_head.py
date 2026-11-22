"""Fit the paper raw visual-only head on explicitly supplied frozen scores."""
import argparse
import json
from pathlib import Path
import torch
from newhead_1117_common import fit_head, raw, metrics

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--calibration',required=True)
    p.add_argument('--evaluation',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--seed',type=int,choices=[42,2027,3407],required=True)
    p.add_argument('--hm-only',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(2)
    cal=torch.load(a.calibration,map_location='cpu',weights_only=False)
    test=torch.load(a.evaluation,map_location='cpu',weights_only=False)
    assert set(cal['image_ids']).isdisjoint(test['image_ids'])
    assert len(set(cal['image_ids']))==len(cal['image_ids'])
    assert len(set(test['image_ids']))==len(test['image_ids'])
    assert cal['class_split']==test['class_split']
    if 'class_names' in cal or 'class_names' in test:
        assert cal['class_names']==test['class_names']
    for d in [cal,test]:
        shape=d['visual'].shape
        assert len(shape)==2 and shape[0]==len(d['image_ids'])
        for k in ['visual','evidence','reliability','labels']:
            assert d[k].shape==shape and torch.isfinite(d[k]).all()
        assert ((d['labels']==0)|(d['labels']==1)).all()
    assert cal['visual'].shape[1]==test['visual'].shape[1]
    classes=sorted(cal['class_split']['head']+cal['class_split']['medium']) if a.hm_only else list(range(cal['visual'].shape[1]))
    fit={k:cal[k][:,classes] for k in ['visual','evidence','reliability','labels']}
    model=fit_head(fit,[1,0,0,0,0,0],a.seed)
    with torch.inference_mode():
        delta=raw(model,test['visual'],test['evidence'],test['reliability'])
        final=test['evidence']+delta
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':model.state_dict(),'fit_ids':cal['image_ids'],'fit_class_indices':classes,'seed':a.seed},out/f'head_{a.seed}.pt')
    torch.save({'scores':final,'image_ids':test['image_ids']},out/f'predictions_{a.seed}.pt')
    result={name:metrics(test['labels'],score,test['class_split']) for name,score in [('Visual',test['visual']),('Evidence',test['evidence']),('Final',final)]}
    (out/f'results_{a.seed}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))

if __name__=='__main__':
    main()
