import sys,time,os,traceback,copy,subprocess
from pathlib import Path
sys.path[:0]=['.springer_pkgs','tmp','.server_pkgs','/mnt/data/mlc8/zyy/files/CSSFE_reproduction_20260910/CLIP','.']
from newhead_1117_common import *
from followup_statistics_v1 import stats
from src.train.common import build_baseline_model
from PIL import Image
from torchvision import transforms
from threadpoolctl import threadpool_limits
import clip
OUT=Path('runs/springer_three_tasks_20261121/clip');OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2);threadpool_limits(2)

def main(dataset):
 out=OUT/dataset;out.mkdir(exist_ok=True)
 if (out/'statistics_complete.json').exists():return
 setup=read(OUT/'weights_ready.json');assert sha(setup['path'])==setup['sha256']
 available=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
 options=[tuple(map(int,line.split(','))) for line in available.strip().splitlines()];gpu,free=max(options,key=lambda item:item[1]);assert free>5000,('GPU memory unavailable',options)
 device=torch.device(f'cuda:{gpu}');model,preprocess=clip.load(setup['path'],device=device,jit=False);model.eval()
 base=ROOT/dataset;parent=read(base/'protocol.json');cal=load(base/'calibration_42.pt');formal=load(base/'formal_42.pt');all_ids=parent['training_ids'];cal_set=set(cal['image_ids']);fit_ids=parent['fit_ids'];assert cal_set.isdisjoint(fit_ids)
 train_payload=load(base/'training_evidence_payload.pt');classes=train_payload['class_names'];training_labels=train_payload['labels'].float();class_count=len(classes)
 prompts=[f'a photo of a {name.replace("_"," ")}' for name in classes]
 with torch.inference_mode():text=model.encode_text(clip.tokenize(prompts).to(device));text=text/text.norm(dim=-1,keepdim=True)
 guide=None
 if dataset=='voc':
  source=read('runs/harmony_voc_main_guided_auxiliary_extraction_v1_20261028/protocol.json');checkpoint=source['auxiliary_score']['guided_crop']['baseline_checkpoint'] if 'auxiliary_score' in source else None
  if checkpoint is None:
   def locate(node):
    if isinstance(node,dict):
     if isinstance(node.get('guided_crop'),dict) and node['guided_crop'].get('enabled'):return node['guided_crop']['baseline_checkpoint']
     for value in node.values():
      answer=locate(value)
      if answer:return answer
   checkpoint=locate(source)
  assert checkpoint;cp=load(checkpoint);guide=build_baseline_model(cp['config']).to(device).eval();guide.load_state_dict(cp['model'])
 else:checkpoint=None
 protocol=dict(dataset=dataset,model='OpenAI CLIP ViT-B/32',weights_sha=setup['sha256'],prompts=prompts,selection='fixed before CLIP evaluation; no cross-class softmax',image_axis=parent['training_ids'],formal_ids_sha=__import__('hashlib').sha256(str(formal['image_ids']).encode()).hexdigest(),views='512-square global plus .55/.85 crops; VOC same frozen Guide attention maxima; COCO center crops',guide_checkpoint=checkpoint,guide_sha=sha(checkpoint) if checkpoint else None,view_aggregation='three per-class scores, shared supervised affine calibration on interpreter-fit images only',score='cosine similarity times 100; report raw average and calibrated evidence separately',head='same e+h(v),64-64,Adam120,calibration229/382,seeds42/2027/3407',evidence_calibration='shared Linear(3,1),feature mean/std on fit images only,BCE logits,Adam.01,120steps',comparison='same images and auxiliary crop geometry; CLIP224 resolution; no diffusion-query budget match, own pretrained data; primary/spatial diffusion views not equivalently encoded',historical_evaluation_exposure=True,script_sha=sha(__file__))
 if (out/'protocol.json').exists():assert read(out/'protocol.json')==protocol
 else:write(out/'protocol.json',protocol)
 tensorize=transforms.Compose([transforms.Resize((512,512),interpolation=transforms.InterpolationMode.BILINEAR),transforms.ToTensor()]);mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None];std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
 def path_for(image_id,split):
  if dataset=='voc':
   meta=read('runs/harmony_clean_main_nc_20261018/protocol/'+('train.json' if split=='train' else 'evaluation.json'));return Path(meta['annotation_dir']).parent/'JPEGImages'/f'{image_id}.jpg'
  root=Path('/mnt/data/mlc8/zjy/datasets/coco');name=f'{int(image_id):012d}.jpg';candidates=[root/('train2017' if split=='train' else 'val2017')/name,root/'images'/('train2017' if split=='train' else 'val2017')/name]
  return next((path for path in candidates if path.exists()),candidates[0])
 def extract(ids,split,save_name):
  target=out/save_name
  if target.exists():
   previous=load(target);assert previous['image_ids']==ids;return previous['features']
  result=[];started=time.monotonic();pilot=[]
  for start in range(0,len(ids),4):
   subset=ids[start:start+4];images=[]
   for image_id in subset:
    with Image.open(path_for(image_id,split)) as image:images.append(tensorize(image.convert('RGB')))
   pixels=torch.stack(images).to(device);batch=len(subset)
   with torch.inference_mode():
    if guide is not None:
     fmap=guide.backbone((pixels-mean)/std);_,attention=guide.label_wise(fmap,return_attention=True)
    requests=[transforms.ToPILImage()(image.cpu()) for image in pixels];index=[(-1,item) for item in range(batch)]
    for category in range(class_count):
     if guide is not None:
      peak=attention[:,category].flatten(1).argmax(1);grid_width=attention.shape[-1];grid_height=attention.shape[-2];ys=((peak//grid_width+.5)*512/grid_height).round().long();xs=((peak%grid_width+.5)*512/grid_width).round().long()
     for scale in [.55,.85]:
      size=round(512*scale)
      for item in range(batch):
       top=int((ys[item]-size//2).clamp(0,512-size)) if guide is not None else (512-size)//2;left=int((xs[item]-size//2).clamp(0,512-size)) if guide is not None else (512-size)//2
       crop=pixels[item,:,top:top+size,left:left+size];requests.append(transforms.ToPILImage()(crop.cpu()));index.append((category,item))
    features=torch.empty(batch,class_count,3);global_features=None;slots={}
    for offset in range(0,len(requests),32):
     encoded=model.encode_image(torch.stack([preprocess(image) for image in requests[offset:offset+32]]).to(device));encoded=encoded/encoded.norm(dim=-1,keepdim=True);scores=(100*encoded@text.T).float().cpu()
     for local,score in enumerate(scores):
      category,item=index[offset+local]
      if category==-1:features[item,:,0]=score
      else:
       slot=slots.get((category,item),1);features[item,category,slot]=score[category];slots[(category,item)]=slot+1
   result.append(features);seen=start+batch
   if seen==100:write(out/f'timing_{split}_100.json',dict(images=100,seconds=time.monotonic()-started,device=str(device),full_split_count=len(ids),view_encodings_per_image=1+2*class_count,shared_gpu=True))
   if seen%100==0:write(out/'state.json',dict(stage='extract',dataset=dataset,split=split,done=seen,total=len(ids),seconds=time.monotonic()-started));print('CLIP_EXTRACT',dataset,split,seen,len(ids),flush=True)
  values=torch.cat(result);torch.save(dict(features=values,image_ids=ids,protocol_sha=sha(out/'protocol.json')),target);return values
 training=extract(all_ids,'train','training_features.pt');lookup={image_id:index for index,image_id in enumerate(all_ids)};fit_index=[lookup[image_id] for image_id in fit_ids];held_index=[lookup[image_id] for image_id in cal['image_ids']];x=training[fit_index];y=training_labels[fit_index];mu=x.mean((0,1));sd=x.std((0,1),unbiased=False).clamp_min(1e-6)
 for seed in SEEDS:
  torch.manual_seed(32000000+seed);calibrator=torch.nn.Linear(3,1);optimizer=torch.optim.Adam(calibrator.parameters(),lr=.01)
  for step in range(120):optimizer.zero_grad();logits=calibrator((x-mu)/sd).squeeze(-1);loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y);loss.backward();optimizer.step()
  with torch.no_grad():e=calibrator((training[held_index]-mu)/sd).squeeze(-1)
  held=load(base/f'calibration_{seed}.pt');assert held['image_ids']==cal['image_ids'];head=fit_head(dict(held,evidence=e,reliability=torch.zeros_like(e)),[1,0,0,0,0,0],seed)
  torch.save(dict(calibrator=calibrator.state_dict(),feature_mean=mu,feature_std=sd,head=head.state_dict(),fit_ids=fit_ids,head_ids=cal['image_ids']),out/f'model_{seed}.pt')
 write(out/'models_frozen.json',dict(before_formal_feature_extraction=True,files={str(seed):sha(out/f'model_{seed}.pt') for seed in SEEDS}))
 evaluation=extract(formal['image_ids'],'formal','formal_features.pt');rows=[]
 for seed in SEEDS:
  cp=load(out/f'model_{seed}.pt');calibrator=torch.nn.Linear(3,1);calibrator.load_state_dict(cp['calibrator']);head=Masked([1,0,0,0,0,0]);head.load_state_dict(cp['head']);head.eval();data=load(base/f'formal_{seed}.pt');assert data['image_ids']==formal['image_ids'] and torch.equal(data['labels'],formal['labels'])
  with torch.no_grad():e=calibrator((evaluation-mu)/sd).squeeze(-1);z=e+raw(head,data['visual'],e,torch.zeros_like(e))
  scores=dict(full=data['final'],clip_final=z,clip_evidence=e,clip_raw=evaluation.mean(-1),diffusion_evidence=data['evidence']);torch.save(dict(scores=scores,labels=data['labels'],image_ids=data['image_ids'],class_split=data['class_split']),out/f'scores_{seed}.pt')
  for name,value in scores.items():rows.append(dict(seed=seed,case=name,metrics=metrics(data['labels'],value,data['class_split'])))
 write(out/'results.json',rows);stats(out,dataset)

if __name__=='__main__':
 for dataset in ['voc','coco']:
  try:main(dataset)
  except BaseException:write(OUT/dataset/'failure.json',dict(traceback=traceback.format_exc()));raise
