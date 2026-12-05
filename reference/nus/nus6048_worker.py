"""Train the registered VG-LT adaptation without evaluation-side selection."""
import argparse, copy, gc, hashlib, json, os, sys, time
from pathlib import Path
sys.path[:0] = ['tmp', '.server_pkgs', '.']
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from src.utils.config import load_config
from src.train.common import build_baseline_model, build_dataset, make_loader
from src.train.train_baseline import run as train_baseline
from src.train.cache_features import _cache_split
from src.train.train_semantic_spatial_harmony import _aligned_payload, _predict
from src.train.train_crossfit_directional_harmony import _train_posterior, _subset_payload
from src.models.semantic_spatial_harmony import SpatialSemanticHarmonyPosterior
import vglt35_head_common as h

R=Path('runs/nus_scene_harmony_60_48_v1_20261126')
DEVICE=torch.device('cuda')

def read(p):return json.loads(Path(p).read_text())
def load(p):return torch.load(p,map_location='cpu',weights_only=False)
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False));os.replace(t,p)
def sha(p):
 z=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4194304),b''):z.update(b)
 return z.hexdigest()
def state(stage,**kw):
 write(R/'worker_state.json',dict(stage=stage,pid=os.getpid(),utc=time.time(),**kw));print(stage,kw,flush=True)
def folds(n,k=3):
 perm=torch.randperm(n,generator=torch.Generator().manual_seed(20261125));f=torch.empty(n,dtype=torch.long);f[perm]=torch.arange(n)%k;return f
def baseline_oof():
 cfg=load_config(R/'baseline_config.json')
 samples=read(cfg['dataset']['train_file']);assert len(samples)==17463
 fs=folds(len(samples));prediction=torch.zeros(17463,33);cover=torch.zeros(17463,dtype=torch.int)
 ref=load('runs/nus_scene_harmony_60_48_v1_20261126/visual/features/features_train.pt')
 assert len(ref['image_ids'])==17463
 for fold in range(3):
  held=torch.where(fs==fold)[0];fit=torch.where(fs!=fold)[0];F=R/'visual_oof'/str(fold);F.mkdir(parents=True,exist_ok=True)
  cp=F/'prediction.pt'
  if not cp.exists():
   write(F/'train.json',[samples[i] for i in fit]);write(F/'held.json',[samples[i] for i in held]);c=copy.deepcopy(cfg)
   c['output_dir']=str(F);c['seed']=42+1009*fold
   c['dataset'].update(train_file=str(F/'train.json'),val_file=str(F/'held.json'),test_file=str(F/'held.json'))
   c['train_baseline'].update(num_workers=0,final_validation_only=True,save_best=False,epochs=36)
   write(F/'config.json',c)
   if not (F/'checkpoints/baseline.pt').exists():state('visual_oof_train',fold=fold);train_baseline(c)
   model=build_baseline_model(c).to(DEVICE);model.load_state_dict(load(F/'checkpoints/baseline.pt')['model']);model.eval()
   d=_cache_split(model,make_loader(build_dataset(c,'val'),batch_size=16,shuffle=False,num_workers=0),DEVICE,False)
   expected=[str(ref['image_ids'][i]) for i in held]
   assert list(map(str,d['image_ids']))==expected
   assert torch.equal(d['labels'].bool(),ref['labels'][held].bool())
   torch.save(dict(visual=d['baseline_logits'].float(),labels=d['labels'],image_ids=d['image_ids'],fit_indices=fit,held_indices=held),cp)
   del model,d;gc.collect();torch.cuda.empty_cache()
  d=load(cp);assert list(map(str,d['image_ids']))==[str(ref['image_ids'][i]) for i in held]
  assert set(d['fit_indices'].tolist()).isdisjoint(d['held_indices'].tolist())
  prediction[held]=d['visual'];cover[held]+=1
 assert torch.equal(cover,torch.ones_like(cover))
 torch.save(dict(visual=prediction,labels=ref['labels'],image_ids=ref['image_ids'],folds=fs),R/'visual_oof.pt')
 write(R/'visual_oof_complete.json',dict(rows=17463,classes=33,folds=3,coverage_once=True,sha256=sha(R/'visual_oof.pt')))

def model_config(recipe,d,text):
 c=copy.deepcopy(recipe['model_config']);c.update(scalar_dim=d['model_trajectory'].shape[-1],spatial_dim=d['spatial_tokens'].shape[-1],num_levels=d['spatial_tokens'].shape[3],text_dim=text.shape[1])
 if c.get('scalar_source_dims'):c['scalar_source_dims']=d['scalar_component_dims']
 return c
def interpreter_predictions():
 cfg=load_config(R/'model_config.json');d=_aligned_payload(cfg,'train');v=load(R/'visual_oof.pt')
 assert list(map(str,d['image_ids']))==list(map(str,v['image_ids']))
 assert torch.equal(d['labels'].bool(),v['labels'].bool())
 d['visual_logits']=d['model_visual_logits']=v['visual'].float()
 text=load(R/'class_text/features/class_text_features.pt')['features'].float();routes=read(R/'route_recipe.json')['routes'];fs=folds(17463);epochs_list=[10,15,25,40]
 for route,recipe in routes.items():
  mc=model_config(recipe,d,text);hs=copy.deepcopy(recipe['harmony_section']);hs['batch_size']=8;seed_base=recipe['seed_offset']+42
  for fold in range(3):
   held=torch.where(fs==fold)[0];fit=torch.where(fs!=fold)[0];missing=[]
   for epoch in epochs_list:
    q=R/'posteriors'/str(epoch)/f'{route}_fold{fold}.pt'
    if not q.exists():missing.append(epoch)
   if not missing:continue
   snapshots={}
   def capture(epoch,model):
    if epoch in missing:snapshots[epoch]={k:x.detach().cpu().clone() for k,x in model.state_dict().items()}
   state('interpreter_oof_fit',route=route,epochs=40,fold=fold,checkpoints=missing)
   trained=_train_posterior(_subset_payload(d,fit),text,mc,hs,{'posterior_epochs':40},seed=seed_base+1009*fold,device=DEVICE,epoch_callback=capture)
   del trained;gc.collect();torch.cuda.empty_cache()
   for epoch in missing:
    snap=snapshots[epoch];m=SpatialSemanticHarmonyPosterior(**mc).to(DEVICE);m.load_state_dict(snap);m.eval()
    pred=_predict(m,_subset_payload(d,held),text,8,DEVICE);q=R/'posteriors'/str(epoch)/f'{route}_fold{fold}.pt';q.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(model=snap,model_config=mc,held=held,fit=fit,pred=pred),q);del m,pred;gc.collect();torch.cuda.empty_cache()
    state('interpreter_oof_checkpoint',route=route,epochs=epoch,fold=fold)
 for epoch in epochs_list:
  P=R/'posteriors'/str(epoch);P.mkdir(parents=True,exist_ok=True)
  if (P/'oof.pt').exists():continue
  outputs={}
  for route in routes:
   z=torch.zeros(17463,33);rel=torch.zeros_like(z)
   for fold in range(3):
    cp=load(P/f'{route}_fold{fold}.pt');assert set(cp['fit'].tolist()).isdisjoint(cp['held'].tolist());z[cp['held']]=cp['pred']['diffusion_logits'];rel[cp['held']]=cp['pred']['reliability']
   outputs[route]=dict(diffusion_logits=z,reliability=rel)
  prob=(.3*outputs['legacy']['diffusion_logits'].sigmoid()+.7*outputs['candidate2']['diffusion_logits'].sigmoid()).clamp(1e-6,1-1e-6)
  cal=dict(visual=v['visual'].float(),evidence=torch.logit(prob),reliability=outputs['candidate2']['reliability'].float(),labels=d['labels'].float(),image_ids=d['image_ids'],class_split=d['class_split'],class_names=d['class_names'])
  torch.save(cal,P/'oof.pt')
 state('interpreter_oof_complete')

def head_data(d,ix):return {k:d[k][ix] for k in ['visual','evidence','reliability','labels']}
def select_head():
 if (R/'selected.json').exists():return
 candidates=[];fs=folds(17463)
 # Every candidate and the selection rule are frozen in protocol.json before evaluation.
 for epochs in [10,15,25,40]:
  d=load(R/'posteriors'/str(epochs)/'oof.pt');E=R/'head_selection'/str(epochs);E.mkdir(parents=True,exist_ok=True)
  for noise in [0.,.25,.5,1.]:
   for alpha in [.5,1.,2.]:
    scores=[]
    for fold in range(3):
     fit=torch.where(fs!=fold)[0];held=torch.where(fs==fold)[0];sub=head_data(d,fit)
     gen=torch.Generator().manual_seed(252511+fold)
     sub['visual']=sub['visual']+noise*torch.randn(sub['visual'].shape,generator=gen)*sub['visual'].std(unbiased=False)
     m=h.fit_head(sub,[1,0,0,0,0,0],42)
     with torch.no_grad():z=d['evidence'][held]+alpha*h.raw(m,d['visual'][held],d['evidence'][held],d['reliability'][held])
     met=h.metrics(d['labels'][held],z,d['class_split']);scores.append(.5*met['mAP']+.5*met['tail_AP'])
    row=dict(epochs=epochs,visual_noise=noise,alpha=alpha,source_score=float(np.mean(scores)),source_fold_scores=scores)
    candidates.append(row);write(E/'candidates.json',[x for x in candidates if x['epochs']==epochs]);state('head_source_selection',candidate=row)
 selected=max(candidates,key=lambda q:q['source_score']);write(R/'head_candidates.json',candidates);write(R/'selected.json',selected)
 d=load(R/'posteriors'/str(selected['epochs'])/'oof.pt')
 for seed in [42,2027,3407]:
  sub=head_data(d,torch.arange(17463));gen=torch.Generator().manual_seed(252511+seed)
  sub['visual']=sub['visual']+selected['visual_noise']*torch.randn(sub['visual'].shape,generator=gen)*sub['visual'].std(unbiased=False)
  m=h.fit_head(sub,[1,0,0,0,0,0],seed)
  torch.save(dict(state_dict=m.state_dict(),mask=[1,0,0,0,0,0],alpha=selected['alpha'],fit_ids=d['image_ids'],seed=seed),R/f'head_{seed}.pt')
 write(R/'heads_frozen.json',dict(selected=selected,heads={str(s):sha(R/f'head_{s}.pt') for s in [42,2027,3407]},evaluation_labels_used_for_selection=False,upstream_visual_guide_all_class_supervised=True))

def deploy_interpreters():
 cfg=load_config(R/'model_config.json');d=_aligned_payload(cfg,'train');v=load(R/'visual_oof.pt');d['visual_logits']=d['model_visual_logits']=v['visual'].float()
 text=load(R/'class_text/features/class_text_features.pt')['features'].float();routes=read(R/'route_recipe.json')['routes'];selected=read(R/'selected.json')
 for route,recipe in routes.items():
  q=R/f'{route}_deployment.pt'
  if q.exists():continue
  mc=model_config(recipe,d,text);hs=copy.deepcopy(recipe['harmony_section']);hs['batch_size']=8;state('deployment_interpreter_fit',route=route,epochs=selected['epochs'])
  m=_train_posterior(d,text,mc,hs,{'posterior_epochs':selected['epochs']},seed=recipe['seed_offset']+42,device=DEVICE)
  torch.save(dict(model={k:x.cpu() for k,x in m.state_dict().items()},model_config=mc,fit_ids=d['image_ids']),q);del m;gc.collect();torch.cuda.empty_cache()
 write(R/'all_models_frozen.json',dict(heads=read(R/'heads_frozen.json'),posteriors={r:sha(R/f'{r}_deployment.pt') for r in routes},before_full_evaluation=True))

def evaluate():
 assert (R/'all_models_frozen.json').exists()
 cfg=load_config(R/'model_config.json');d=_aligned_payload(cfg,'val');text=load(R/'class_text/features/class_text_features.pt')['features'].float();train=load(R/'visual_oof.pt')
 assert len(d['image_ids'])==17463 and set(map(str,d['image_ids'])).isdisjoint(map(str,train['image_ids']))
 preds={}
 for route in ['legacy','candidate2']:
  cp=load(R/f'{route}_deployment.pt');m=SpatialSemanticHarmonyPosterior(**cp['model_config']).to(DEVICE);m.load_state_dict(cp['model']);preds[route]=_predict(m,d,text,8,DEVICE);del m;gc.collect();torch.cuda.empty_cache()
 p=(.3*preds['legacy']['diffusion_logits'].sigmoid()+.7*preds['candidate2']['diffusion_logits'].sigmoid()).clamp(1e-6,1-1e-6);e=torch.logit(p);rel=preds['candidate2']['reliability'].float();v=d['visual_logits'].float()
 rows=[]
 for seed in [42,2027,3407]:
  cp=load(R/f'head_{seed}.pt');m=h.Masked(cp['mask']);m.load_state_dict(cp['state_dict']);m.eval()
  with torch.no_grad():final=e+cp['alpha']*h.raw(m,v,e,rel)
  independent=e.numpy()+cp['alpha']*h.numpy_head(cp['state_dict'],cp['mask'],dict(visual=v,evidence=e,reliability=rel));error=float(np.abs(final.numpy()-independent).max());assert error<2e-4
  scores=dict(visual=v,evidence=e,reliability=rel,final=final,labels=d['labels'],image_ids=d['image_ids'],class_split=d['class_split'],class_names=d['class_names'])
  torch.save(scores,R/f'predictions_{seed}.pt')
  rows.append(dict(seed=seed,Visual=h.metrics(d['labels'],v,d['class_split']),Evidence=h.metrics(d['labels'],e,d['class_split']),Final=h.metrics(d['labels'],final,d['class_split']),independent_forward_max_error=error,predictions_sha256=sha(R/f'predictions_{seed}.pt')))
 result=dict(rows=rows,final_tail_AP_mean=float(np.mean([x['Final']['tail_AP'] for x in rows])),target_overall=60.,target_few=48.,metric_scale='percent',few_group_mapping='few_mAP equals tail_AP under the fixed 10-class tail group',shared_upstream_visual_seed=42,head_seeds=[42,2027,3407],test_rows=17463,train_rows=17463,target_reached=False)
 result['final_mAP_mean']=float(np.mean([x['Final']['mAP'] for x in rows])); result['final_few_mAP_mean']=result['final_tail_AP_mean']; result['target_reached']=result['final_mAP_mean']>=60. and result['final_few_mAP_mean']>=48.
 write(R/'results.json',result)
 if result['target_reached']:write(R/'TARGET_REACHED.json',result)
 else:write(R/'below_target.json',result)
 state('evaluation_finished',final_tail_AP=result['final_tail_AP_mean'],final_few_mAP=result['final_few_mAP_mean'],target_reached=result['target_reached'])

if __name__=='__main__':
 torch.set_num_threads(2);threadpool_limits(2)
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['visual_oof','fit','evaluate']);args=p.parse_args()
 try:
  if args.stage=='visual_oof':baseline_oof()
  elif args.stage=='fit':interpreter_predictions();select_head();deploy_interpreters()
  else:evaluate()
 except BaseException:
  import traceback
  write(R/f'failure_{args.stage}.json',dict(traceback=traceback.format_exc(),time=time.time()));raise
