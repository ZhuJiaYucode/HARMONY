"""Recompute archived NUS conditional statistics and verify exact partitions."""
from pathlib import Path
import json,collections
import numpy as np
from scipy.stats import ttest_rel,t
R=Path(__file__).resolve().parents[1]
read=lambda p:json.loads((R/p).read_text(encoding='utf8'))
d=read('results/nus/results.json');archive=read('results/nus/paired_statistics.json')
assert [r['seed'] for r in d['rows']]==[42,2027,3407]
train=read('configs/nus/source_partitions.json');test=read('configs/nus/evaluation_ids.json')
assert len(train['training_ids'])==len(set(train['training_ids']))==17463
assert len(test['evaluation_ids'])==len(set(test['evaluation_ids']))==17463
assert set(train['training_ids']).isdisjoint(test['evaluation_ids'])
assert collections.Counter(train['fold_by_training_row'])=={0:5821,1:5821,2:5821}
rows=[]
for metric,key in [('mAP','mAP'),('Few AP','tail_AP')]:
 a=np.array([r['Visual'][key] for r in d['rows']]);b=np.array([r['Final'][key] for r in d['rows']]);delta=b-a
 result=ttest_rel(b,a,alternative='two-sided');manual=delta.mean()/(delta.std(ddof=1)/np.sqrt(3))
 assert abs(manual-result.statistic)<1e-9 and abs(result.pvalue-2*t.sf(abs(manual),2))<1e-14
 saved=next(r for r in archive['rows'] if r['dataset']=='NUS' and r['metric']==metric)
 assert np.isclose(result.pvalue,saved['p_raw'],rtol=1e-12,atol=0)
 rows.append(dict(metric=metric,visual_mean=float(a.mean()),final_mean=float(b.mean()),gain_pp=float(delta.mean()),t=float(result.statistic),p_raw=float(result.pvalue)))
order=np.argsort([r['p_raw'] for r in rows]);adj=np.empty(2);adj[order]=np.minimum(1,np.maximum.accumulate(np.array([rows[i]['p_raw'] for i in order])*[2,1]))
for row,p in zip(rows,adj):
 row['p_Holm_NUS_two']=float(p);saved=next(r for r in archive['rows'] if r['dataset']=='NUS' and r['metric']==row['metric']);assert np.isclose(p,saved['p_Holm_NUS_two'],rtol=1e-12,atol=0)
print(json.dumps(dict(passed=True,train_test_disjoint=True,fold_sizes=[5821]*3,df=2,scope='Three head seeds conditional on a fixed upstream visual/evidence pipeline; not three independent full trainings',rows=rows),indent=2))
