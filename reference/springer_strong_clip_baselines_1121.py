import sys,time,traceback,subprocess
from pathlib import Path
sys.path[:0]=['.springer_pkgs','tmp','.server_pkgs','/mnt/data/mlc8/zyy/files/CSSFE_reproduction_20260910/CLIP','.']
from newhead_1117_common import *
from followup_statistics_v1 import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from PIL import Image
from threadpoolctl import threadpool_limits
import clip
OUT=Path('runs/springer_three_tasks_20261121/strong_clip');OUT.mkdir(exist_ok=True)
torch.set_num_threads(2);threadpool_limits(2)
CS=[.01,.1,1.,10.];ALPHAS=[0.,.25,.5,.75,1.]

def main(dataset):
 out=OUT/dataset;out.mkdir(exist_ok=True)
 if (out/'statistics_complete.json').exists():return
 setup=read('runs/springer_three_tasks_20261121/clip/weights_ready.json');assert sha(setup['path'])==setup['sha256'];parent=read(ROOT/dataset/'protocol.json');training=load(ROOT/dataset/'training_evidence_payload.pt');formal=load(ROOT/dataset/'formal_42.pt');ids=parent['training_ids'];assert ids==training['image_ids'];lookup={image_id:index for index,image_id in enumerate(ids)};fit_index=[lookup[image_id] for image_id in parent['fit_ids']];cal_index=[lookup[image_id] for image_id in parent['head_calibration_ids']]
 write(out/'protocol.json',dict(dataset=dataset,seeds=SEEDS,method='supervised frozen CLIP image linear probe; training-side selected score fusion with current frozen visual anchor',clip_weights_sha=setup['sha256'],image_view='global image only; official CLIP224 preprocess',fit_images=parent['fit_ids'],validation_images=parent['head_calibration_ids'],refit_images=ids,regularization_grid=CS,fusion_grid=ALPHAS,selection_metric='all-class macro AP on training-side held images; ties follow grid order',scale='each score standardized by mean/std on fit images only, pooled image/class values',linear_probe='one binary L2 logistic regression per class,lbfgs,max_iter1000,no class weights',pure_probe_selection='best C separately by held macro AP',fusion_selection='joint C and alpha by held macro AP',formal_for_selection=False,reference='existing current e+h(v) outputs; no ASL/DB training',external_pretraining='CLIP WIT pretrained image encoder; differs from diffusion',cost='global CLIP has fewer views; not a query-budget matched evidence control',source_sha=sha(__file__)))
 gpu_memory=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True);gpu,free=max([tuple(map(int,line.split(','))) for line in gpu_memory.strip().splitlines()],key=lambda item:item[1]);assert free>3000
 device=f'cuda:{gpu}';encoder,preprocess=clip.load(setup['path'],device=device,jit=False);encoder.eval()
 def extract(image_ids,split):
  path=out/f'{split}_image_features.pt'
  if path.exists():
   cached=load(path);assert cached['image_ids']==image_ids;return cached['features'].numpy()
  output=[];started=time.monotonic()
  if dataset=='voc':meta=read('runs/harmony_clean_main_nc_20261018/protocol/'+('train.json' if split=='train' else 'evaluation.json'))
  for start in range(0,len(image_ids),32):
   images=[]
   for image_id in image_ids[start:start+32]:
    if dataset=='voc':source=Path(meta['annotation_dir']).parent/'JPEGImages'/f'{image_id}.jpg'
    else:
     candidates=[Path('/mnt/data/mlc8/zjy/datasets/coco')/folder/('train2017' if split=='train' else 'val2017')/f'{int(image_id):012d}.jpg' for folder in ['', 'images']];source=next(candidate for candidate in candidates if candidate.exists())
    with Image.open(source) as image:images.append(preprocess(image.convert('RGB')))
   with torch.inference_mode():features=encoder.encode_image(torch.stack(images).to(device)).float();features=features/features.norm(dim=-1,keepdim=True);output.append(features.cpu())
   write(out/'state.json',dict(stage='global_clip_feature_extraction',split=split,done=min(start+32,len(image_ids)),total=len(image_ids),seconds=time.monotonic()-started))
  result=torch.cat(output);torch.save(dict(image_ids=image_ids,features=result,weights_sha=setup['sha256']),path);return result.numpy()
 x=extract(ids,'train');y=training['labels'].numpy();del encoder;torch.cuda.empty_cache()
 def fit_features(index,strength):
  fitted=[]
  for category in range(y.shape[1]):
   labels=y[index,category]
   if len(np.unique(labels))<2:fitted.append(float(labels.mean()));continue
   classifier=LogisticRegression(C=strength,max_iter=1000,solver='lbfgs',random_state=42);classifier.fit(x[index],labels);fitted.append(classifier)
  return fitted
 def apply(fitted,features):return np.stack([np.full(len(features),value,dtype=float) if isinstance(value,float) else value.decision_function(features) for value in fitted],axis=1)
 def macro(labels,scores):return float(average_precision_score(labels,scores,average=None).mean())
 fitted={};dev={};norm={}
 for strength in CS:
  models=fit_features(fit_index,strength);fit_scores=apply(models,x[fit_index]);norm[strength]=(float(fit_scores.mean()),float(fit_scores.std().clip(1e-6)));dev[strength]=apply(models,x[cal_index]);fitted[strength]=models;print('PROBE_GRID',dataset,strength,flush=True)
 pure_strength=max(CS,key=lambda strength:macro(y[cal_index],dev[strength]));selection=[]
 for seed in SEEDS:
  visual=load(ROOT/dataset/f'training_visual_{seed}.pt');assert visual['image_ids']==ids;visual=visual['visual'].numpy();vmean,vstd=float(visual[fit_index].mean()),float(visual[fit_index].std().clip(1e-6));candidates=[]
  for strength in CS:
   mean,std=norm[strength];p=(dev[strength]-mean)/std
   for alpha in ALPHAS:candidates.append(dict(C=strength,alpha=alpha,held_macro=macro(y[cal_index],alpha*p+(1-alpha)*(visual[cal_index]-vmean)/vstd)))
  best=max(candidates,key=lambda row:row['held_macro']);selection.append(dict(seed=seed,pure_C=pure_strength,fusion=best,all_candidates=candidates,visual_mean=vmean,visual_std=vstd));write(out/'selection.json',selection)
 import pickle
 required=sorted({pure_strength}|{row['fusion']['C'] for row in selection});final_models={strength:fit_features(list(range(len(x))),strength) for strength in required}
 with (out/'models.pkl').open('wb') as stream:pickle.dump(final_models,stream)
 write(out/'frozen_before_formal.json',dict(model_sha=sha(out/'models.pkl'),selection_sha=sha(out/'selection.json')))
 encoder,preprocess=clip.load(setup['path'],device=device,jit=False);encoder.eval();evaluation=extract(formal['image_ids'],'formal');del encoder;torch.cuda.empty_cache();rows=[]
 for item in selection:
  seed=item['seed'];reference=load(ROOT/dataset/f'formal_{seed}.pt');strength=item['fusion']['C'];mean,std=norm[strength];probe=apply(final_models[pure_strength],evaluation);combined=item['fusion']['alpha']*(apply(final_models[strength],evaluation)-mean)/std+(1-item['fusion']['alpha'])*(reference['visual'].numpy()-item['visual_mean'])/item['visual_std'];scores=dict(full=reference['final'],clip_linear_probe=torch.from_numpy(probe).float(),clip_linear_visual_fusion=torch.from_numpy(combined).float())
  torch.save(dict(scores=scores,image_ids=reference['image_ids'],labels=reference['labels'],class_split=reference['class_split']),out/f'scores_{seed}.pt')
  for name,value in scores.items():rows.append(dict(seed=seed,case=name,metrics=metrics(reference['labels'],value,reference['class_split'])))
 write(out/'results.json',rows);stats(out,dataset)

if __name__=='__main__':
 for dataset in ['voc','coco']:
  try:main(dataset)
  except BaseException:write(OUT/dataset/'failure.json',dict(traceback=traceback.format_exc()));raise
