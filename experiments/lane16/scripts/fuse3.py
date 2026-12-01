import sys, numpy as np
L='C:/Users/<local-user>/比賽/ai cup/aicup-go-2026/exp/t1/r1_methods_20261124/'
sys.path[:0]=[L+'lane1','C:/Users/<local-user>/比賽/ai cup/aicup-go-2026']
from study import ranking, paired_ci, standardize as Z, RELEASE
from round2 import transform
SC=L+'lane16/scores/'
def reord(src,k,t):
    a=[{v:i for i,v in enumerate(src['qids'])}[q] for q in t['qids']]; b=[{v:i for i,v in enumerate(src['pids'])}[p] for p in t['pids']]
    return src[k][np.ix_(a,b)].astype(float)
D=[]
for i in range(5):
    ep=f'v2_e{i}'; p=dict(np.load(RELEASE/'eval/E2r_pred'/f'pred_{ep}.npz'))
    a=dict(np.load(SC+f'cat6_{ep}.npz')); b=dict(np.load(SC+f'cat6big_{ep}.npz'))
    D.append(dict(answers=p['answers'],group=p['group'],E=Z(p['scores'].astype(float)),
                  lr10=Z(reord(a,'lr10',p)),lr20=Z(reord(a,'lr20',p)),lr40=Z(reord(b,'lr40',p))))
def score(fn): return [ranking(fn(d),d['answers'])[1] for d in D]
def summ(v,base):
    sel=float(np.mean([x.mean() for x in v[:3]])); dl=np.concatenate(v[3:])-np.concatenate(base[3:])
    return f"sel {sel:.5f} dsel {sel-float(np.mean([x.mean() for x in base[:3]])):+.5f} ddiag {dl.mean():+.5f} ci {[round(x,4) for x in paired_ci(dl,D[3:])]}"
ref=score(lambda d:transform(Z(d['E']+d['lr20']),.25,.5))
print('REF (lr20 lam1, IS .25/.5)', summ(ref,ref))
for name,fn in [('ens10_20_40',lambda d:Z((d['lr10']+d['lr20']+d['lr40'])/3)),('ens20_40',lambda d:Z((d['lr20']+d['lr40'])/2))]:
    for lam in (1,1.5):
        print(name,lam,summ(score(lambda d,fn=fn,lam=lam:transform(Z(d['E']+lam*fn(d)),.25,.5)),ref))
for t in (.15,.25,.4):
    for w in (.25,.5,.75,1.):
        if (t,w)==(.25,.5): continue
        print('IS',t,w,summ(score(lambda d,t=t,w=w:transform(Z(d['E']+d['lr20']),t,w)),ref))
