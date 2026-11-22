import sys,time,traceback,os
from pathlib import Path
sys.path[:0]=['tmp','.server_pkgs','.']
from newhead_1117_common import *
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
ROOT_OUT=Path('runs/springer_three_tasks_20261121/clip')
SEED_PROCESS=3548137
torch.set_num_threads(2);threadpool_limits(2)

def verify(dataset):
 out=ROOT_OUT/dataset;protocol=read(out/'protocol.json');train=load(out/'training_features.pt');test=load(out/'formal_features.pt');parent=read(ROOT/dataset/'protocol.json');train_labels=load(ROOT/dataset/'training_evidence_payload.pt')['labels'];assert train['image_ids']==parent['training_ids'];assert set(train['image_ids']).isdisjoint(test['image_ids'])
 freeze=read(out/'models_frozen.json');assert (out/'models_frozen.json').stat().st_mtime<= (out/'formal_features.pt').stat().st_mtime
 lookup={image_id:index for index,image_id in enumerate(train['image_ids'])};fit=[lookup[image_id] for image_id in parent['fit_ids']];held=[lookup[image_id] for image_id in parent['head_calibration_ids']];assert set(fit).isdisjoint(held)
 audit=[]
 for seed in SEEDS:
  cp=load(out/f'model_{seed}.pt');assert sha(out/f'model_{seed}.pt')==freeze['files'][str(seed)];assert cp['fit_ids']==parent['fit_ids'] and cp['head_ids']==parent['head_calibration_ids'];x=train['features'][fit];mu=x.mean((0,1));sd=x.std((0,1),unbiased=False).clamp_min(1e-6);assert torch.equal(mu,cp['feature_mean']) and torch.equal(sd,cp['feature_std'])
  # Independent affine matrix forward, then independently re-fit the declared head.
  st=cp['calibrator'];affine=lambda values:(((values.double()-mu.double())/sd.double())@st['weight'][0].double()+st['bias'][0].double()).float()
  cal=load(ROOT/dataset/f'calibration_{seed}.pt');calibrator=torch.nn.Linear(3,1);calibrator.load_state_dict(st)
  with torch.no_grad():e=calibrator((train['features'][held]-mu)/sd).squeeze(-1)
  retrained=fit_head(dict(cal,evidence=e,reliability=torch.zeros_like(e)),[1,0,0,0,0,0],seed);state_error=max(float((retrained.state_dict()[key].float()-value.float()).abs().max()) for key,value in cp['head'].items());assert state_error<2e-4,('head replay drift',dataset,seed,state_error)
  ref=load(ROOT/dataset/f'formal_{seed}.pt');scores=load(out/f'scores_{seed}.pt');assert scores['image_ids']==ref['image_ids']==test['image_ids'] and torch.equal(scores['labels'],ref['labels']) and torch.equal(scores['scores']['full'],ref['final']);ev=affine(test['features']);ev_error=float((ev-scores['scores']['clip_evidence']).abs().max());assert ev_error<2e-4
  final=ev.numpy()+numpy_head(cp['head'],[1,0,0,0,0,0],dict(visual=ref['visual'],evidence=ev,reliability=torch.zeros_like(ev)));head_error=float(abs(final-scores['scores']['clip_final'].numpy()).max());assert head_error<2e-4
  for name,value in scores['scores'].items():
   current=metrics(scores['labels'],value,scores['class_split']);stored=next(item['metrics'] for item in read(out/'results.json') if item['seed']==seed and item['case']==name);assert max(abs(current[key]-stored[key]) for key in ['mAP','head_AP','medium_AP','tail_AP'])<1e-8
  audit.append(dict(seed=seed,evidence_forward_error=ev_error,final_forward_error=head_error,head_refit_state_error=state_error,predictions_sha=sha(out/f'scores_{seed}.pt')))
 write(out/'independent_audit.json',dict(passed=True,rows=audit,train_test_disjoint=True,fit_head_disjoint=True,metrics_recomputed=True,models_frozen_before_formal=True,protocol_sha=sha(out/'protocol.json'),source_sha=sha(__file__)))

def direct_stats(dataset):
 out=ROOT_OUT/dataset;names=['diffusion_evidence','clip_evidence','clip_raw','full','clip_final'];group_names=['mAP','Head','Medium','Tail'];draws={};points={};rows=[]
 for seed in SEEDS:
  data=load(out/f'scores_{seed}.pt');y=data['labels'].numpy();count,classes=y.shape;split=data['class_split'];groups=[list(range(classes)),split['head'],split['medium'],split['tail']];rng=np.random.default_rng(1611);weights=np.stack([np.bincount(rng.integers(count,size=count),minlength=count) for _ in range(1000)]).astype(np.int16)
  for name in names:
   scores=data['scores'][name].numpy();ap=average_precision_score(y,scores,average=None);point=np.array([ap[group].mean()*100 for group in groups]);points[name]=points.get(name,np.zeros(4))+point/3;rows.append(dict(seed=seed,case=name,metrics=point.tolist()));matrix=np.empty((1000,classes))
   for category in range(classes):
    order=np.argsort(-scores[:,category],kind='stable');sorted_score=scores[order,category];ends=np.r_[np.flatnonzero(sorted_score[:-1]!=sorted_score[1:]),count-1];labels=y[order,category].astype(np.int16)
    for start in range(0,1000,25):
     current=weights[start:start+25,order];total=current.cumsum(1)[:,ends];tp=(current*labels).cumsum(1)[:,ends];matrix[start:start+25,category]=(np.diff(tp,prepend=0,axis=1)*tp/total.clip(1)).sum(1)/tp[:,-1].clip(1)
   aggregate=100*np.stack([matrix[:,group].mean(1) for group in groups],1);draws[name]=draws.get(name,np.zeros_like(aggregate))+aggregate/3
 contrasts={}
 for first,second in [('diffusion_evidence','clip_evidence'),('diffusion_evidence','clip_raw'),('full','clip_final'),('clip_final','clip_evidence'),('full','diffusion_evidence')]:
  difference=draws[first]-draws[second];contrasts[first+'_minus_'+second]=dict(point=(points[first]-points[second]).tolist(),CI95=np.quantile(difference,[.025,.975],axis=0).tolist())
 write(out/'direct_evidence_ci.json',dict(dataset=dataset,metric_order=group_names,points={key:value.tolist() for key,value in points.items()},per_seed=rows,contrasts=contrasts,draw_count=1000,random_seed=1611,unit='paired images, same draws across seeds, conditional on frozen models/classes',absent_positive_rule='class AP0 in a draw with no positives, identically across arms',source_sha=sha(__file__)))
 write(out/'finalization_complete.json',dict(complete=True,independent_audit_sha=sha(out/'independent_audit.json'),direct_ci_sha=sha(out/'direct_evidence_ci.json')))

if __name__=='__main__':
 for dataset in ['voc','coco']:
  out=ROOT_OUT/dataset
  if (out/'finalization_complete.json').exists():continue
  while not (out/'statistics_complete.json').exists():
   if (out/'failure.json').exists():raise RuntimeError('CLIP experiment failure, retained for diagnosis')
   try:os.kill(SEED_PROCESS,0)
   except ProcessLookupError:raise RuntimeError('CLIP experiment handle missing before completion; inspect before restarting')
   time.sleep(20)
  try:verify(dataset);direct_stats(dataset);print('CLIP_FINALIZED',dataset,flush=True)
  except BaseException:write(out/'finalization_failure.json',dict(traceback=traceback.format_exc()));raise
