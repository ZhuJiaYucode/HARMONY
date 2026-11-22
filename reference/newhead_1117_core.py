from pathlib import Path
import sys,time,fcntl,argparse
sys.path[:0]=['tmp','.server_pkgs','.']
import torch,numpy as np
import torch.nn.functional as F
from threadpoolctl import threadpool_limits
from newhead_1117_common import *

def fit_linear(d,seed,converged=False):
    torch.manual_seed(32000000+seed)
    v,e,y=[d[k].float() for k in ['visual','evidence','labels']]
    mu=v.mean();sd=v.std(unbiased=False).clamp_min(1e-6);x=(v-mu)/sd
    m=torch.nn.Linear(1,1);torch.nn.init.zeros_(m.weight);torch.nn.init.zeros_(m.bias)
    if not converged:
        opt=torch.optim.Adam(m.parameters(),lr=.003,weight_decay=.0001)
        for epoch in range(120):
            opt.zero_grad();delta=m(x.unsqueeze(-1)).squeeze(-1)
            gen=torch.Generator().manual_seed((32000000+seed)*1000+epoch)
            loss,_=h.sampled_pairwise_preservation_loss(e+delta,e,y,delta,gen,h.LossConfig(1024,0.,.25,.001));assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step()
        return dict(kind='linear',state_dict=m.state_dict(),mean=mu,std=sd,optimizer='same Adam120 budget')
    # Stronger optimization reference prevents an under-converged linear straw man.
    ev=[];vx=[];ww=[];valid=[]
    for c in range(y.shape[1]):
        pos=torch.where(y[:,c]>0)[0];neg=torch.where(y[:,c]<=0)[0]
        if len(pos) and len(neg):valid.append((c,pos,neg))
    for c,pos,neg in valid:
        ev.append((e[pos,c,None]-e[neg,c][None,:]).flatten())
        vx.append((x[pos,c,None]-x[neg,c][None,:]).flatten())
        ww.append(torch.full((len(pos)*len(neg),),1/(len(valid)*len(pos)*len(neg))))
    ev=torch.cat(ev).double();vx=torch.cat(vx).double();ww=torch.cat(ww).double();xx=x.double()
    ab=torch.nn.Parameter(torch.zeros(2,dtype=torch.float64))
    opt=torch.optim.LBFGS([ab],lr=1,max_iter=120,tolerance_grad=1e-10,tolerance_change=1e-12,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad();delta=ab[0]*xx+ab[1]
        loss=(F.softplus(-(ev+ab[0]*vx))*ww).sum()+.001*delta.square().mean();loss.backward();return loss
    opt.step(closure);loss=float(closure());grad=float(ab.grad.abs().max())
    return dict(kind='linear_converged',coefficients=ab.detach(),mean=mu,std=sd,optimizer='fixed max120 LBFGS, exhaustive calibration pairs; stronger optimization diagnostic',calibration_loss=loss,gradient_max=grad,calibration_pair_count=len(ev))

def linear_forward(cp,v):
    x=(v.float()-cp['mean'])/cp['std']
    if cp['kind']=='linear':return x*cp['state_dict']['weight'].reshape(())+cp['state_dict']['bias'].reshape(())
    ab=cp['coefficients'];return ab[0]*x.double()+ab[1]

def main(dataset):
    torch.set_num_threads(2);threadpool_limits(2);R=ROOT/dataset;O=R/'core';O.mkdir(exist_ok=True)
    lock=open(O/'execution.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (O/'complete.json').exists():print('CORE_ALREADY_COMPLETE',dataset);return
    assert read(R/'inputs_complete.json')['all_three_passed']
    started=time.monotonic();plan=read(R/'protocol.json');trial_names=['standalone_v','full_input64','linear_adam120','linear_converged']+[f'permutation_refit_{p}' for p in PERMUTATIONS]
    write(O/'protocol.json',dict(parent_protocol_sha256=sha(R/'protocol.json'),trials=trial_names,seeds=SEEDS,permutation_seeds=PERMUTATIONS,refit_train_permutation_offset=100000,frozen_E_removal_aliases=['A3_frozen_residual','A5','B2'],training_budget='120epochs/Adam.003/wd.0001/L2.001, except separately reported convex linear optimization diagnostic',preservation=0,full_input64_coco_reused=True,no_formal_label_selection=True))
    timing=[]
    for seed in SEEDS:
        cal=load(R/f'calibration_{seed}.pt')
        for trial in trial_names:
            path=O/f'head_{trial}_{seed}.pt'
            if path.exists():continue
            write(O/'state.json',dict(state='fitting_CPU',seed=seed,trial=trial));t=time.monotonic()
            if trial.startswith('linear'):
                cp=fit_linear(cal,seed,trial=='linear_converged')
            elif trial=='full_input64' and dataset=='coco':
                source=Path('runs/coco_asl488_tail_sampling_v1_20261116/input_ablation_raw_revision_v1')/f'head_full_{seed}.pt';old=load(source)
                assert old['mask']==[1]*6 and old['raw'] and old['preservation']==0
                cp=dict(kind='mlp',state_dict=old['state_dict'],mask=[1]*6,reused_source=str(source),reused_source_sha256=sha(source))
            else:
                d=cal;mask=[1]*6 if trial=='full_input64' else [1,0,0,0,0,0]
                if trial.startswith('permutation_refit_'):
                    p=int(trial.rsplit('_',1)[1]);ix=permutation(len(cal['image_ids']),cal['labels'].shape[1],p+100000)
                    d=dict(cal,evidence=shuffle_columns(cal['evidence'],ix))
                m=fit_head(d,mask,seed,trial=='standalone_v');cp=dict(kind='mlp',state_dict=m.state_dict(),mask=mask)
            cp.update(seed=seed,trial=trial,fit_ids=cal['image_ids'],calibration_input_sha256=sha(R/f'calibration_{seed}.pt'))
            torch.save(cp,path);timing.append(dict(seed=seed,trial=trial,seconds=time.monotonic()-t));write(O/'fit_timing.json',timing)
    write(O/'all_heads_frozen.json',dict(heads={f'{t}_{s}':sha(O/f'head_{t}_{s}.pt') for s in SEEDS for t in trial_names},before_new_formal_evaluation=True))
    results=[];audits=[]
    for seed in SEEDS:
        d=load(R/f'formal_{seed}.pt');cal=load(R/f'calibration_{seed}.pt');v,e,r=[d[k].float() for k in ['visual','evidence','reliability']]
        source=(Path('runs/voc_asl_cross_recipe_v1_20261116')/str(seed)/'head.pt') if dataset=='voc' else Path('runs/coco_asl488_tail_sampling_v1_20261116/input_ablation_raw_revision_v1')/f'head_visual_conditioned_{seed}.pt'
        cp=load(source);m=Masked([1,0,0,0,0,0]);m.load_state_dict(cp['state_dict']);m.eval()
        with torch.no_grad():delta=raw(m,v,e,r)
        assert float((e+delta-d['final']).abs().max())<2e-4
        scores={'visual_baseline':v,'evidence_only':e,'full':d['final'],'frozen_residual_only':delta}
        for trial in trial_names:
            path=O/f'head_{trial}_{seed}.pt';cp=load(path)
            if cp['kind'].startswith('linear'):
                z=e+linear_forward(cp,v);error=0.
            else:
                mask=cp['mask'];m=Masked(mask);m.load_state_dict(cp['state_dict']);m.eval()
                reference=d
                if trial.startswith('permutation_refit_'):
                    p=int(trial.rsplit('_',1)[1]);ix=permutation(len(d['image_ids']),v.shape[1],p);reference=dict(d,evidence=shuffle_columns(e,ix))
                with torch.no_grad():dd=raw(m,v,reference['evidence'],r);z=dd if trial=='standalone_v' else reference['evidence']+dd
                independent=numpy_head(cp['state_dict'],mask,reference)
                expected=independent if trial=='standalone_v' else reference['evidence'].numpy()+independent
                error=float(np.abs(expected-z.numpy()).max());assert error<2e-4,error
                if trial=='full_input64' and dataset=='coco':
                    original=load(Path('runs/coco_asl488_tail_sampling_v1_20261116/input_ablation_raw_revision_v1')/f'pred_full_{seed}.pt')
                    assert original['image_ids']==d['image_ids'] and torch.equal(original['labels'],d['labels'])
                    assert float((z-original['scores']).abs().max())<2e-4
            scores[trial]=z
            audits.append(dict(seed=seed,trial=trial,numpy_error=error,fit_formal_disjoint=set(cp['fit_ids']).isdisjoint(d['image_ids']),head_sha256=sha(path)))
        for p in PERMUTATIONS:
            ix=permutation(len(d['image_ids']),v.shape[1],p);scores[f'permutation_frozen_{p}']=shuffle_columns(e,ix)+delta
        for name,z in scores.items():
            assert torch.isfinite(z).all()
            results.append(dict(seed=seed,case=name,metrics=metrics(d['labels'],z,d['class_split'])))
        torch.save(dict(scores=scores,image_ids=d['image_ids'],labels=d['labels'],class_names=d['class_names'],class_split=d['class_split']),O/f'scores_{seed}.pt')
        print('CORE_EVAL_PASS',dataset,seed,flush=True)
    write(O/'results.json',results);write(O/'independent_audit.json',dict(rows=audits,all_fit_formal_disjoint=all(a['fit_formal_disjoint'] for a in audits),prediction_hashes={str(s):sha(O/f'scores_{s}.pt') for s in SEEDS},frozen_zeroing_alias='frozen_residual_only is A3 frozen, A5, B2; independent standalone_v is different'))
    write(O/'complete.json',dict(training_evaluation_independent_numpy_audit_complete=True,seconds=time.monotonic()-started,CI_pending=True));write(O/'state.json',dict(state='core_complete_CI_pending'))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('dataset',choices=['voc','coco']);a=ap.parse_args()
    try:main(a.dataset)
    except BaseException:
        import traceback
        write(ROOT/a.dataset/'core'/'failure.json',dict(traceback=traceback.format_exc()));raise
