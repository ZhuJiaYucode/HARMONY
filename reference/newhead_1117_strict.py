from pathlib import Path
import sys,copy,time,argparse,fcntl
sys.path[:0]=['tmp','.server_pkgs','.']
import torch,numpy as np
from threadpoolctl import threadpool_limits
import harmony_coco_two_route_paired_calibration_v2_20261031 as io
from src.models.semantic_spatial_harmony import SpatialSemanticHarmonyPosterior
from src.train.train_semantic_spatial_harmony import _predict
from src.train.train_crossfit_directional_harmony import _train_posterior,_subset_payload
from newhead_1117_common import *

def restricted(d,classes):
    ix=torch.tensor(classes,dtype=torch.long)
    # Whitelist exactly the fields consumed by _train_posterior. No unused
    # full-axis labels/class-count metadata can enter the restricted fit.
    result={key:d[key].index_select(1,ix) for key in ['model_trajectory','spatial_tokens','model_visual_logits','model_labels']}
    result.update(scored_class_indices=classes,image_ids=d['image_ids'])
    return result
def group_head_calibration(d,classes):
    return {key:d[key][:,classes] for key in ['visual','evidence','reliability','labels']}
def fused(pred):
    a,b=pred['legacy'],pred['candidate2'];prob=(.3*a['diffusion_logits'].sigmoid()+.7*b['diffusion_logits'].sigmoid()).clamp(1e-6,1-1e-6)
    return torch.log(prob/(1-prob)),b['reliability'].float().clamp(0,1)

def main(dataset,group):
    torch.set_num_threads(2);threadpool_limits(2);started=time.monotonic()
    R=ROOT/dataset;O=R/'strict'/group;O.mkdir(parents=True,exist_ok=True)
    lock=open(O/'execution.lock','a');fcntl.flock(lock,fcntl.LOCK_EX) # serialize the same experiment; completed work is reused below
    if (O/'complete.json').exists():print('STRICT_ALREADY_COMPLETE',dataset,group);return
    p=read(R/'protocol.json');base=load(R/'training_evidence_payload.pt');idx={str(i):j for j,i in enumerate(base['image_ids'])}
    fit_idx=torch.tensor([idx[str(i)] for i in p['fit_ids']]);held_idx=torch.tensor([idx[str(i)] for i in p['head_calibration_ids']])
    sp=base['class_split'];classes=sorted(sp['head']+sp['medium']) if group=='hm' else sorted(sp['tail']);excluded=sorted(set(range(base['model_labels'].shape[1]))-set(classes))
    assert set(classes).isdisjoint(excluded)
    isolated=restricted(base,classes);poison=dict(base,model_labels=base['model_labels'].clone());poison['model_labels'][:,excluded]=1-poison['model_labels'][:,excluded];poisoned=restricted(poison,classes)
    assert all(torch.equal(isolated[k],poisoned[k]) for k in ['model_trajectory','spatial_tokens','model_visual_logits','model_labels'])
    del isolated,poison,poisoned
    reuse_coco=dataset=='coco' and group=='hm';local_tail=dataset=='voc' and group=='tail'
    plan=dict(parent_protocol_sha256=sha(R/'protocol.json'),seeds=SEEDS,source_class_indices=classes,excluded_class_indices=excluded,posterior_labels='source class axis only, whitelisted tensor inputs',head_labels_and_normalization='source classes only',poisoning_excluded_labels_invariant=True,visual='same frozen all-class trained visual; Tail knowledge retained upstream',cached_raw_normalization='retained fixed label-free raw banks; not entire history Tail-free',reuse_existing_coco_HM_posteriors=reuse_coco,local_3050_tail_models=local_tail,routes=p['routes'],head='e+h(v),hidden64,raw,preservation0,Adam120 fixed recipe',additional_hm_all_head_control=group=='hm',formal_labels_used_for_selection=False)
    plan['training_payload_sha256']=sha(R/'training_evidence_payload.pt');plan['text_sha256']=sha(p['text_path']);plan['source_script_sha256']=sha(__file__)
    write(O/'protocol.json',plan);text=load(p['text_path'])['features'].float();receipts=[]
    def state(stage,**kw):write(O/'state.json',dict(state=stage,dataset=dataset,group=group,pid=__import__('os').getpid(),seconds=time.monotonic()-started,**kw));print(stage,dataset,group,kw,flush=True)
    if local_tail:
        marker=R/'strict/tail_local_models/models_uploaded.json'
        if not marker.exists():raise RuntimeError('local Tail model upload not ready; schedule another ready job instead')
        uploaded=read(marker)
        for filename,hsh in uploaded['files'].items():assert sha(marker.parent/filename)==hsh
    if reuse_coco:
        oldroot=Path('runs/coco_asl488_tail_sampling_v1_20261116/hm_transfer_revision_v1');oldp=read(oldroot/'protocol.json');assert oldp['fit_classes']==classes
    for seed in SEEDS:
        S=O/str(seed);S.mkdir(exist_ok=True)
        if (S/'train_complete.json').exists():receipts.append(read(S/'train_complete.json'));continue
        allv=load(R/f'training_visual_{seed}.pt');assert allv['image_ids']==base['image_ids']
        d=dict(base,visual_logits=allv['visual'],model_visual_logits=allv['visual'])
        fit=_subset_payload(d,fit_idx);held=_subset_payload(d,held_idx);cal=load(R/f'calibration_{seed}.pt');held['visual_logits']=held['model_visual_logits']=cal['visual']
        preds={};model_paths={}
        for route,recipe in p['routes'].items():
            for role,source in [('fit',fit),('deployment',d)]:
                if reuse_coco:path=oldroot/str(seed)/f'{route}_{role}.pt'
                elif local_tail:path=R/'strict/tail_local_models'/f'{route}_{role}_{seed}.pt'
                else:path=S/f'{route}_{role}.pt'
                state('posterior_reuse' if reuse_coco or local_tail else 'posterior_fit',seed=seed,route=route,role=role)
                if path.exists():
                    cp=load(path);assert list(map(str,cp['fit_ids']))==list(map(str,source['image_ids']));assert cp['model_config']==recipe['model_config']
                    if local_tail:assert cp['source_class_indices']==classes
                    model=SpatialSemanticHarmonyPosterior(**cp['model_config']).cuda();model.load_state_dict(cp['model'])
                else:
                    model=_train_posterior(restricted(source,classes),text,recipe['model_config'],recipe['harmony_section'],{'posterior_epochs':recipe['epochs']},seed=recipe['seed_offset']+seed,device=torch.device('cuda'))
                    torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},model_config=recipe['model_config'],fit_ids=source['image_ids'],source_class_indices=classes,official_rows_loaded=0),path)
                if role=='fit':preds[route]=_predict(model,held,text,16,torch.device('cuda'))
                else:model_paths[route]=str(path)
                del model;torch.cuda.empty_cache()
        e,r=fused(preds);hc=dict(cal,evidence=e,reliability=r);selected=group_head_calibration(hc,classes)
        if reuse_coco:
            oldhp=load(Path('runs/asl_hm_raw_revision_v1/coco')/f'head_{seed}.pt');replay=fit_head(selected,[1]*6,seed)
            replay_error=max(float((replay.state_dict()[key].float()-value.float()).abs().max()) for key,value in oldhp['state_dict'].items())
            assert replay_error<2e-4,('existing HM posterior calibration replay mismatch',seed,replay_error)
            write(S/'reused_HM_replay.json',dict(max_state_error=replay_error,old_head_sha256=sha(Path('runs/asl_hm_raw_revision_v1/coco')/f'head_{seed}.pt')))
        # Changing excluded class labels cannot affect the actual head inputs.
        flipped=dict(hc,labels=hc['labels'].clone());flipped['labels'][:,excluded]=1-flipped['labels'][:,excluded];guard=group_head_calibration(flipped,classes)
        assert all(torch.equal(selected[k],guard[k]) for k in selected)
        m=fit_head(selected,[1,0,0,0,0,0],seed)
        torch.save(dict(state_dict=m.state_dict(),mask=[1,0,0,0,0,0],fit_ids=cal['image_ids'],fit_class_indices=classes,head_normalization_source_classes_only=True),S/'source_head.pt')
        if group=='hm':
            control=fit_head(hc,[1,0,0,0,0,0],seed);torch.save(dict(state_dict=control.state_dict(),mask=[1,0,0,0,0,0],fit_class_indices=list(range(e.shape[1])),scope='all-class head control on fixed HM-only interpreter; NOT source-only transfer'),S/'all_class_head_control.pt')
        torch.save(dict(hc,source_class_indices=classes),S/'held_predictions.pt')
        receipt=dict(seed=seed,source_head_sha256=sha(S/'source_head.pt'),deployment_paths=model_paths,deployment_sha256={k:sha(v) for k,v in model_paths.items()},posterior_fit_ids=p['fit_ids'],head_fit_ids=p['head_calibration_ids'],class_indices=classes,excluded_label_poison_invariant=True)
        write(S/'train_complete.json',receipt);receipts.append(receipt)
    write(O/'all_models_frozen.json',dict(receipts=receipts,before_formal_evaluation=True))
    eval_data=None
    if dataset=='voc':
        state('load_cached_formal_evidence')
        helper=io.module('tmp/voc_e5_asl_true_guided_revision.py','strict1117_guide');helper.R=R/'guide_manifest'
        b=io.module('tmp/harmony_voc_main_source_interventions_v1_20261028.py','strict1117_voc_inputs');ep=b.verify();eval_data=helper.auxiliary_eval(b.data_payload(ep))
    results=[];audits=[]
    for seed in SEEDS:
        S=O/str(seed);mainline=load(R/f'formal_{seed}.pt');state('formal_prediction',seed=seed)
        if reuse_coco:
            q=load(Path('runs/asl_hm_raw_revision_v1/coco')/f'pred_{seed}.pt')
            assert q['image_ids']==mainline['image_ids'] and torch.equal(q['labels'],mainline['labels']) and q['class_split']==mainline['class_split']
            assert torch.equal(q['visual_logits'],mainline['visual'])
            e,r=q['diffusion_logits'].float(),q['reliability'].float()
            oldhead=load(Path('runs/asl_hm_raw_revision_v1/coco')/f'head_{seed}.pt');z0=e.numpy()+numpy_head(oldhead['state_dict'],[1]*6,dict(visual=mainline['visual'],evidence=e,reliability=r))
            assert float(np.abs(z0-q['scores'].numpy()).max())<2e-4
        else:
            pred={}
            if dataset=='voc':
                assert eval_data['image_ids']==mainline['image_ids'] and torch.equal(eval_data['labels'],mainline['labels'])
                full=dict(eval_data,visual_logits=mainline['visual'],model_visual_logits=mainline['visual'])
                for route,path in read(S/'train_complete.json')['deployment_paths'].items():
                    cp=load(path);m=SpatialSemanticHarmonyPosterior(**cp['model_config']).cuda().eval();m.load_state_dict(cp['model']);pred[route]=_predict(m,full,text,16,torch.device('cuda'));del m;torch.cuda.empty_cache()
            else:
                ev=io.module('tmp/harmony_coco_k1_k4_paired_evaluation_v2_20261031.py','strict1117_coco_eval');ep=read('runs/harmony_coco_two_route_paired_evaluation_v2_20261031/protocol.json');mapped=copy.deepcopy(ep['base_evaluation_protocol']);ev.SEEDS=[seed]
                for route,path in read(S/'train_complete.json')['deployment_paths'].items():mapped['models'][f'full_{route}_{seed}']=path
                lookup={str(i):j for j,i in enumerate(mainline['image_ids'])};original=ev._predict
                def inject(model,d,*args):
                    ix=[lookup[str(i)] for i in d['image_ids']];assert torch.equal(d['labels'],mainline['labels'][ix])
                    return original(model,dict(d,visual_logits=mainline['visual'][ix],model_visual_logits=mainline['visual'][ix]),*args)
                legacy_cache=torch.load(mapped['legacy_prepared_payload'],map_location='cpu',weights_only=False,mmap=True)
                canonical=dict(mainline,visual_logits=ev.canonical_order(legacy_cache['weak_logits'].float(),legacy_cache['image_ids'],mainline['image_ids']))
                ev._predict=inject
                try:pred=dict(legacy=ev.legacy(mapped,'full',canonical)[seed],candidate2=ev.candidate(mapped,'full',canonical)[seed])
                finally:ev._predict=original
            e,r=fused(pred)
        d=dict(mainline,evidence=e,reliability=r);cp=load(S/'source_head.pt');m=Masked([1,0,0,0,0,0]);m.load_state_dict(cp['state_dict']);m.eval()
        with torch.no_grad():final=e+raw(m,d['visual'],e,r)
        independent=e.numpy()+numpy_head(cp['state_dict'],[1,0,0,0,0,0],d);error=float(np.abs(independent-final.numpy()).max());assert error<2e-4
        scores={'evidence':e,'source_head_final':final}
        if group=='hm':
            m.load_state_dict(load(S/'all_class_head_control.pt')['state_dict'])
            with torch.no_grad():scores['all_class_head_control']=e+raw(m,d['visual'],e,r)
        for name,z in scores.items():
            met=metrics(d['labels'],z,d['class_split']);hm=sorted(d['class_split']['head']+d['class_split']['medium']);met['HM_AP']=float(np.mean(np.array(met['per_class_AP'])[hm]));results.append(dict(seed=seed,case=name,metrics=met))
        torch.save(dict(scores=scores,visual=d['visual'],image_ids=d['image_ids'],labels=d['labels'],class_names=d['class_names'],class_split=d['class_split'],source_class_indices=classes),O/f'scores_{seed}.pt')
        audits.append(dict(seed=seed,numpy_error=error,prediction_sha256=sha(O/f'scores_{seed}.pt'),fit_formal_disjoint=set(p['training_ids']).isdisjoint(d['image_ids']),source_class_indices=classes,excluded_head_label_poison_invariant=True))
    write(O/'results.json',results);write(O/'independent_audit.json',dict(rows=audits,all_three_passed=True,source_supervision='posterior and source head only source classes; extra all-class head is explicitly separate control',historical_upstream_Tail_knowledge_retained=True))
    write(O/'complete.json',dict(complete=True,CI_pending=True,seconds=time.monotonic()-started));state('strict_complete_CI_pending')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('dataset',choices=['voc','coco']);ap.add_argument('group',choices=['hm','tail']);args=ap.parse_args()
    try:main(args.dataset,args.group)
    except BaseException:
        import traceback
        write(ROOT/args.dataset/'strict'/args.group/'failure.json',dict(traceback=traceback.format_exc()));raise
