from pathlib import Path
import hashlib,json,os,torch,numpy as np
from sklearn.metrics import average_precision_score
import order_preserving_residual_v1 as h

ROOT=Path('runs/harmony_newhead_ablation_v1_1117')
SEEDS=[42,2027,3407]
PERMUTATIONS=[16112026,16112027,16112028,16112029,16112030]
SCALES=[0.,.25,.5,.75,1.,1.25,1.5,2.]
def load(p):return torch.load(p,map_location='cpu',weights_only=False)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    x=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):x.update(b)
    return x.hexdigest()
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp')
    t.write_text(json.dumps(d,indent=2,allow_nan=False));os.replace(t,p)
class Masked(h.SharedOrderPreservingResidual):
    def __init__(self,mask):super().__init__(64,2.);self.mask=torch.tensor(mask)
    def raw_features(self,v,e,r):return super().raw_features(v,e,r)*self.mask
def raw(m,v,e,r):return m.network((m.raw_features(v,e,r)-m.feature_mean)/m.feature_std).squeeze(-1)
def fit_head(d,mask,seed,standalone=False,epochs=120):
    torch.manual_seed(32000000+seed);m=Masked(mask);v,e,r,y=[d[k].float() for k in ['visual','evidence','reliability','labels']]
    if standalone:e=torch.zeros_like(e);r=torch.zeros_like(r)
    m.fit_normalization(v,e,r);opt=torch.optim.Adam(m.parameters(),lr=.003,weight_decay=.0001)
    for epoch in range(epochs):
        opt.zero_grad();delta=raw(m,v,e,r);z=delta if standalone else e+delta
        gen=torch.Generator().manual_seed((32000000+seed)*1000+epoch)
        loss,_=h.sampled_pairwise_preservation_loss(z,e,y,delta,gen,h.LossConfig(1024,0.,.25,.001))
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step()
    return m.eval()
def metrics(y,z,sp):
    ap=average_precision_score(y.numpy(),z.numpy(),average=None)*100
    result=dict(mAP=float(ap.mean()),head_AP=float(ap[sp['head']].mean()),medium_AP=float(ap[sp['medium']].mean()),tail_AP=float(ap[sp['tail']].mean()),per_class_AP=ap.tolist())
    return result
def permutation(n,c,seed):
    gen=torch.Generator().manual_seed(seed)
    return torch.stack([torch.randperm(n,generator=gen) for _ in range(c)],dim=1)
def shuffle_columns(x,index):return x.gather(0,index)
def numpy_head(st,mask,d):
    v,e,r=[d[k].float().numpy() for k in ['visual','evidence','reliability']]
    x=np.stack([v,e,r,v-e,np.abs(v-e),v*e],-1).astype(np.float32)*np.array(mask,dtype=np.float32)
    x=(x-st['feature_mean'].numpy())/st['feature_std'].numpy()
    for layer in [0,2,4]:
        x=x.astype(np.float64)@st[f'network.{layer}.weight'].numpy().astype(np.float64).T+st[f'network.{layer}.bias'].numpy()
        if layer<4:x=np.tanh(x)
    return x.squeeze(-1)
