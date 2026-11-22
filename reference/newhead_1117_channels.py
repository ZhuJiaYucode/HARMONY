"""Cached-channel interventions; no diffusion or visual training."""
from pathlib import Path
import sys,copy,time,argparse,fcntl,os
sys.path[:0]=['tmp','.server_pkgs','.']
import torch,numpy as np
from threadpoolctl import threadpool_limits
import harmony_coco_two_route_paired_calibration_v2_20261031 as io
from src.models.semantic_spatial_harmony import SpatialSemanticHarmonyPosterior
from src.train.train_semantic_spatial_harmony import _predict
from src.train.train_crossfit_directional_harmony import _train_posterior,_subset_payload
from newhead_1117_common import *
from newhead_1117_strict import fused

_k1_banks={}
def voc_auxiliary_single_noise(d):
    from src.models.semantic_harmony import reduce_diffusion_trajectory
    split='train' if len(d['image_ids'])==1142 else 'evaluation'
    assert len(d['image_ids']) in [1142,4952]
    root=Path('runs/harmony_voc_main_guided_auxiliary_extraction_v1_20261028/banks')
    if split not in _k1_banks:
        b=load(root/f'{split}.pt');normalizer=load(root/'train.pt')['normalizer']
        assert normalizer['fitted_on_training_only'] and normalizer['fitting_samples']==1142
        replay=reduce_diffusion_trajectory((b['raw'].float()-normalizer['mean'])/normalizer['std'])
        assert torch.equal(replay,b['trajectory'])
        value=reduce_diffusion_trajectory((b['raw'].float()[...,:1,:]-normalizer['mean'])/normalizer['std'])
        _k1_banks[split]=(b['image_ids'],b['labels'],replay,value)
    ids,y,replay,value=_k1_banks[split];lookup={str(i):j for j,i in enumerate(ids)};ix=[lookup[str(i)] for i in d['image_ids']]
    assert torch.equal(y[ix],d['labels']) and torch.equal(replay[ix],d['model_trajectory'][...,36:])
    scalar=d['model_trajectory'].clone();scalar[...,36:]=value[ix]
    return dict(d,trajectory=scalar,model_trajectory=scalar)

def transform(d,variant):
    if variant=='auxiliary_single_noise':return voc_auxiliary_single_noise(d)
    x=d['model_trajectory'];s=d['spatial_tokens']
    assert x.shape[-1]==72 and s.shape[-1]==35
    scalar=torch.zeros_like(x);spatial=torch.zeros_like(s)
    for offset in [0,36]:
        if variant=='target_only':scalar[...,offset+12:offset+16]=x[...,offset+12:offset+16]
        elif variant=='no_comparator':scalar[...,offset:offset+16]=x[...,offset:offset+16]
        elif variant=='no_spatial':scalar[...,offset:offset+32]=x[...,offset:offset+32]
        else:raise ValueError(variant)
    if variant=='no_comparator':spatial[...,16:32]=s[...,16:32]
    return dict(d,trajectory=scalar,model_trajectory=scalar,spatial_tokens=spatial,model_visual_attention=None,model_confounder_tokens=None)

def main(dataset,variant):
    torch.set_num_threads(2);threadpool_limits(2);t=time.monotonic();R=ROOT/dataset;O=R/'channels'/variant;O.mkdir(parents=True,exist_ok=True)
    lock=open(O/'execution.lock','a');fcntl.flock(lock,fcntl.LOCK_EX) # wait for identical in-flight experiment, then reuse complete marker
    if (O/'complete.json').exists():return
    p=read(R/'protocol.json');original=load(R/'training_evidence_payload.pt');base=transform(original,variant)
    assert torch.equal(base['labels'],original['labels']) and torch.equal(base['model_labels'],original['model_labels'])
    text=load(p['text_path'])['features'].float();idx={str(i):j for j,i in enumerate(base['image_ids'])}
    fit_idx=torch.tensor([idx[str(i)] for i in p['fit_ids']]);held_idx=torch.tensor([idx[str(i)] for i in p['head_calibration_ids']])
    write(O/'protocol.json',dict(dataset=dataset,variant=variant,seeds=SEEDS,parent_sha256=sha(R/'protocol.json'),training_payload_sha256=sha(R/'training_evidence_payload.pt'),script_sha256=sha(__file__),scalar_layout='two banks, each nine scalar features with interleaved mean/std/max/min',target_only='retain only negative_error=-target denoising error (channel3), remove spatial',no_comparator='retain target/unconditional scalar channels0..3; retain spatial T-U mean/rms columns16..31 only',no_spatial='remove all spatial tokens AND comparator spatial_contrast scalar channel8; retain scalar0..7',retained='class text and visual predictor fixed, no class softmax',head='e+h(v),hidden64,raw,preservation0,fixed Adam120',input_zeroing='zero normalized excluded features, never evaluation-label selected',new_diffusion_queries=False,new_visual_training=False))
    def state(stage,**kw):write(O/'state.json',dict(state=stage,pid=os.getpid(),seconds=time.monotonic()-t,**kw));print(dataset,variant,stage,kw,flush=True)
    receipts=[]
    for seed in SEEDS:
        S=O/str(seed);S.mkdir(exist_ok=True)
        if (S/'train_complete.json').exists():receipts.append(read(S/'train_complete.json'));continue
        v=load(R/f'training_visual_{seed}.pt');assert v['image_ids']==base['image_ids']
        d=dict(base,visual_logits=v['visual'],model_visual_logits=v['visual']);fit=_subset_payload(d,fit_idx);held=_subset_payload(d,held_idx);cal=load(R/f'calibration_{seed}.pt');held['visual_logits']=held['model_visual_logits']=cal['visual'];pred={};paths={}
        for route,recipe in p['routes'].items():
            for role,source in [('fit',fit),('deployment',d)]:
                path=S/f'{route}_{role}.pt';state('posterior_fit',seed=seed,route=route,role=role)
                if path.exists():
                    cp=load(path);assert cp['fit_ids']==source['image_ids'] and cp['variant']==variant and cp['model_config']==recipe['model_config']
                    m=SpatialSemanticHarmonyPosterior(**cp['model_config']).cuda();m.load_state_dict(cp['model'])
                else:
                    m=_train_posterior(source,text,recipe['model_config'],recipe['harmony_section'],{'posterior_epochs':recipe['epochs']},seed=recipe['seed_offset']+seed,device=torch.device('cuda'))
                    torch.save(dict(model={k:v.detach().cpu() for k,v in m.state_dict().items()},model_config=recipe['model_config'],fit_ids=source['image_ids'],variant=variant),path)
                if role=='fit':pred[route]=_predict(m,held,text,16,torch.device('cuda'))
                else:paths[route]=str(path)
                del m;torch.cuda.empty_cache()
        e,r=fused(pred);hc=dict(cal,evidence=e,reliability=r);m=fit_head(hc,[1,0,0,0,0,0],seed)
        torch.save(dict(state_dict=m.state_dict(),mask=[1,0,0,0,0,0],fit_ids=cal['image_ids']),S/'head.pt');torch.save(hc,S/'held_predictions.pt')
        receipt=dict(seed=seed,deployment_paths=paths,deployment_sha256={k:sha(v) for k,v in paths.items()},head_sha256=sha(S/'head.pt'));write(S/'train_complete.json',receipt);receipts.append(receipt)
    write(O/'all_models_frozen.json',dict(before_formal_evaluation=True,receipts=receipts))
    del original,base,d,fit,held
    eval_data=None
    if dataset=='voc':
        helper=io.module('tmp/voc_e5_asl_true_guided_revision.py','channels1117_guide');helper.R=R/'guide_manifest'
        b=io.module('tmp/harmony_voc_main_source_interventions_v1_20261028.py','channels1117_voc_inputs');eval_data=transform(helper.auxiliary_eval(b.data_payload(b.verify())),variant)
    results=[];audits=[]
    for seed in SEEDS:
        S=O/str(seed);mainline=load(R/f'formal_{seed}.pt');state('formal_prediction',seed=seed);pred={}
        if dataset=='voc':
            assert eval_data['image_ids']==mainline['image_ids'] and torch.equal(eval_data['labels'],mainline['labels'])
            full=dict(eval_data,visual_logits=mainline['visual'],model_visual_logits=mainline['visual'])
            for route,path in read(S/'train_complete.json')['deployment_paths'].items():
                cp=load(path);m=SpatialSemanticHarmonyPosterior(**cp['model_config']).cuda().eval();m.load_state_dict(cp['model']);pred[route]=_predict(m,full,text,16,torch.device('cuda'));del m;torch.cuda.empty_cache()
        else:
            ev=io.module('tmp/harmony_coco_k1_k4_paired_evaluation_v2_20261031.py','channels1117_coco_eval');ep=read('runs/harmony_coco_two_route_paired_evaluation_v2_20261031/protocol.json');mapped=copy.deepcopy(ep['base_evaluation_protocol']);ev.SEEDS=[seed]
            for route,path in read(S/'train_complete.json')['deployment_paths'].items():mapped['models'][f'full_{route}_{seed}']=path
            lookup={str(i):j for j,i in enumerate(mainline['image_ids'])};predict=ev._predict
            def inject(model,d,*args):
                ix=[lookup[str(i)] for i in d['image_ids']];assert torch.equal(d['labels'],mainline['labels'][ix])
                return predict(model,transform(dict(d,visual_logits=mainline['visual'][ix],model_visual_logits=mainline['visual'][ix]),variant),*args)
            legacy_cache=torch.load(mapped['legacy_prepared_payload'],map_location='cpu',weights_only=False,mmap=True)
            canonical=dict(mainline,visual_logits=ev.canonical_order(legacy_cache['weak_logits'].float(),legacy_cache['image_ids'],mainline['image_ids']))
            ev._predict=inject
            try:pred=dict(legacy=ev.legacy(mapped,'full',canonical)[seed],candidate2=ev.candidate(mapped,'full',canonical)[seed])
            finally:ev._predict=predict
        e,r=fused(pred);d=dict(mainline,evidence=e,reliability=r);cp=load(S/'head.pt');m=Masked([1,0,0,0,0,0]);m.load_state_dict(cp['state_dict']);m.eval()
        with torch.no_grad():final=e+raw(m,d['visual'],e,r)
        err=float(np.abs(e.numpy()+numpy_head(cp['state_dict'],[1,0,0,0,0,0],d)-final.numpy()).max());assert err<2e-4
        scores={'evidence':e,'final':final}
        for case,z in scores.items():results.append(dict(seed=seed,case=case,metrics=metrics(d['labels'],z,d['class_split'])))
        out=O/f'scores_{seed}.pt';torch.save(dict(scores=scores,image_ids=d['image_ids'],labels=d['labels'],class_names=d['class_names'],class_split=d['class_split']),out)
        audits.append(dict(seed=seed,numpy_error=err,prediction_sha256=sha(out),fit_formal_disjoint=set(p['training_ids']).isdisjoint(d['image_ids'])))
    write(O/'results.json',results);write(O/'independent_audit.json',dict(rows=audits,all_three_passed=True));write(O/'complete.json',dict(complete=True,CI_pending=True,seconds=time.monotonic()-t));state('complete_CI_pending')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('dataset',choices=['voc','coco']);ap.add_argument('variant',choices=['target_only','no_comparator','no_spatial','auxiliary_single_noise']);a=ap.parse_args()
    assert a.variant!='auxiliary_single_noise' or a.dataset=='voc','COCO uses audited existing K1 posteriors in a separate reuse worker'
    try:main(a.dataset,a.variant)
    except BaseException:
        import traceback
        write(ROOT/a.dataset/'channels'/a.variant/'failure.json',dict(traceback=traceback.format_exc()));raise
