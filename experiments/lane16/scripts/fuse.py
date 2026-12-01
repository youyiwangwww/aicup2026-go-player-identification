import sys, json, numpy as np
L='C:/Users/<local-user>/比賽/ai cup/aicup-go-2026/exp/t1/r1_methods_20261124/'
sys.path[:0]=[L+'lane1', 'C:/Users/<local-user>/比賽/ai cup/aicup-go-2026']
from study import ranking, paired_ci, standardize, RELEASE
from round2 import transform
SC=L+'lane16/scores/'
def adj(s,t=.25,w=.5): return transform(standardize(s),t,w)
def reord(src,key_src,target):
    a=[{v:i for i,v in enumerate(src['qids'])}[q] for q in target['qids']]
    b=[{v:i for i,v in enumerate(src['pids'])}[p] for p in target['pids']]
    return src[key_src][np.ix_(a,b)].astype(float)
eps=[f'v2_e{i}' for i in range(5)]
D=[]
for ep in eps:
    p=dict(np.load(RELEASE/'eval/E2r_pred'/f'pred_{ep}.npz'))
    s=dict(np.load(SC+f'cat6_{ep}.npz'))
    d=dict(answers=p['answers'],group=p['group'],N=p['N'],color=p['color'],E2r=p['scores'].astype(float))
    for k in ('lr5','lr10','lr20','cos'): d[k]=reord(s,k,p)
    D.append(d)
def score(fn):
    return [ranking(fn(d),d['answers'])[1] for d in D]
def summ(v,base=None):
    sel=float(np.mean([x.mean() for x in v[:3]])); diag=float(np.concatenate(v[3:]).mean())
    out=dict(sel=round(sel,5),diag=round(diag,5))
    if base is not None:
        dl=np.concatenate(v[3:])-np.concatenate(base[3:])
        out['dsel']=round(sel-float(np.mean([x.mean() for x in base[:3]])),5)
        out['ddiag']=round(float(dl.mean()),5); out['ci']=[round(x,5) for x in paired_ci(dl,D[3:])]
    return out
Z=standardize
res={}
b0=score(lambda d:d['E2r']); res['E2r']=summ(b0)
m1=score(lambda d:adj(d['E2r'])); res['M1']=summ(m1,b0)
for k in ('lr5','lr10','lr20'):
    res[f'{k}_alone']=summ(score(lambda d,k=k:d[k]),m1)
    res[f'{k}_alone_IS']=summ(score(lambda d,k=k:adj(d[k])),m1)
    for lam in (0.5,1,1.5,2,3,4):
        res[f'{k}_lam{lam}']=summ(score(lambda d,k=k,lam=lam:adj(Z(d['E2r'])+lam*Z(d[k]))),m1)
        res[f'{k}_lam{lam}_noIS']=summ(score(lambda d,k=k,lam=lam:Z(d['E2r'])+lam*Z(d[k])),m1)
for k,v in res.items(): print(k,v)
best=max((k for k in res if 'lam' in k),key=lambda k:res[k]['sel'])
print('BEST by selection:',best,res[best])
json.dump(res,open(L+'lane16/fuse_results.json','w'),indent=1)
