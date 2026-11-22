"""Q17 Q3: remove every Unconditional-dependent scalar/spatial input; refit frozen recipe."""
import sys,os,traceback
from pathlib import Path
sys.path[:0]=['tmp','.server_pkgs','.']
import torch
import newhead_1117_channels as ch
from newhead_1117_common import ROOT,write,read,sha,load
VARIANT='no_unconditional'
SCALAR=[3,4,5,8]
SPATIAL=list(range(16))+[32,33,34]

def transform(d,variant):
 assert variant==VARIANT
 x=d['model_trajectory'];s=d['spatial_tokens']
 assert x.shape[-1]==72 and s.shape[-1]==35
 a=torch.zeros_like(x);b=torch.zeros_like(s)
 for offset in [0,36]:
  for k in SCALAR:a[...,offset+4*k:offset+4*k+4]=x[...,offset+4*k:offset+4*k+4]
 b[...,SPATIAL]=s[...,SPATIAL]
 return dict(d,trajectory=a,model_trajectory=a,spatial_tokens=b,model_visual_attention=None,model_confounder_tokens=None)

def preflight(ds):
 O=ROOT/ds/'channels'/VARIANT;O.mkdir(parents=True,exist_ok=True)
 inv=read(ROOT/'Q17_cache_inventory.json')
 banks=(["runs/harmony_clean_main_nc_20261018/fixed512_full_evidence_shared_20261019/banks/train.pt","runs/harmony_voc_main_guided_auxiliary_extraction_v1_20261028/banks/train.pt"] if ds=='voc' else ["runs/coco_harmony_terminal_allclass_scalar_train_gpu0/features/diffusion_scores_train.pt","runs/coco_harmony_terminal_allclass_evidence_train_gpu0/features/diffusion_scores_train.pt"])
 for path in banks:
  check=inv[path]['matched_margin_check'];assert check['finite'] and check['max_error']==0
 d=load(ROOT/ds/'training_evidence_payload.pt')
 # Check a whole image across all classes/timesteps/layers/tokens, without full-cache cloning.
 small=dict(d,model_trajectory=d['model_trajectory'][:1],spatial_tokens=d['spatial_tokens'][:1]);z=transform(small,VARIANT)
 x=small['model_trajectory'].clone();s=small['spatial_tokens'].clone()
 allowed=[o+4*k+j for o in [0,36] for k in SCALAR for j in range(4)]
 forbidden=[j for j in range(72) if j not in allowed];sf=[j for j in range(35) if j not in SPATIAL]
 x[...,forbidden]=12345;s[...,sf]=-12345
 zz=transform(dict(small,model_trajectory=x,spatial_tokens=s),VARIANT)
 assert torch.equal(z['model_trajectory'],zz['model_trajectory']) and torch.equal(z['spatial_tokens'],zz['spatial_tokens'])
 assert torch.equal(z['model_trajectory'][...,allowed],small['model_trajectory'][...,allowed])
 assert torch.equal(z['spatial_tokens'][...,SPATIAL],small['spatial_tokens'][...,SPATIAL])
 receipt=dict(passed=True,dataset=ds,variant=VARIANT,allowed_scalar_channels=SCALAR,allowed_spatial_columns=SPATIAL,forbidden_scalar_columns=forbidden,forbidden_spatial_columns=sf,raw_margin_identity_max_error=0.,raw_margin_identity='m=(-Lplus)-(-Lminus), checked BEFORE statistics over all training raw observations in both banks',excluded_input_perturbation_invariance=True,normalization='retained existing train-only normalized pure-query functions; no subtraction of reduced std/max/min',class_text_and_comparator_selection='fixed; removing diffusion query does not remove target category semantics',script_sha256=sha(__file__),base_runner_sha256=sha('tmp/newhead_1117_channels.py'),inventory_sha256=sha(ROOT/'Q17_cache_inventory.json'),new_diffusion_extraction=False)
 write(O/'Q17_preflight.json',receipt)
 return receipt

if __name__=='__main__':
 ds=sys.argv[1];assert ds in ['voc','coco'];receipt=preflight(ds)
 if len(sys.argv)>2 and sys.argv[2]=='--preflight-only':print(receipt);sys.exit(0)
 ch.transform=transform
 parentwrite=ch.write
 def audited_write(path,obj):
  if Path(path).name=='protocol.json':obj=dict(obj,Q17_dependency_audit=receipt,query_configuration='Target+Comparator; Unconditional removed',no_unconditional='retain scalar3,4,5,8 and spatial0:16,32:35; delete all other channels')
  return parentwrite(path,obj)
 ch.write=audited_write
 try:ch.main(ds,VARIANT)
 except BaseException:
  write(ROOT/ds/'channels'/VARIANT/'failure.json',dict(traceback=traceback.format_exc()));raise
