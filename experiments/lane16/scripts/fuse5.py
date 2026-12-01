"""Stack evaluation: z(E2r)+lam*z(lr20)+mu*z(extra) -> method 1, vs REF (lam=1,mu=0). args: prefix:key ..."""
import sys, numpy as np
L='C:/Users/<local-user>/比賽/ai cup/aicup-go-2026/exp/t1/r1_methods_20261124/'
sys.path[:0]=[L+'lane1','C:/Users/<local-user>/比賽/ai cup/aicup-go-2026']
from study import ranking, paired_ci, standardize as Z, RELEASE
from round2 import transform
SC=L+'lane16/scores/'
def reord(src,k,t):
    a=[{v:i for i,v in enumerate(src['qids'])}[q] for q in t['qids']]; b=[{v:i for i,v in enumerate(src['pids'])}[p] for p in t['pids']]
    return src[k][np.ix_(a,b)].astype(float)
specs=[s.split(':') for s in sys.argv[1:]]
D=[]
for i in range(5):
    ep=f'v2_e{i}'; p=dict(np.load(RELEASE/'eval/E2r_pred'/f'pred_{ep}.npz'))
    d=dict(answers=p['answers'],group=p['group'],N=p['N'],color=p['color'],E=Z(p['scores'].astype(float)),
           lr=Z(reord(dict(np.load(SC+f'cat6_{ep}.npz')),'lr20',p)))
    for pre,k in specs: d[f'{pre}:{k}']=Z(reord(dict(np.load(SC+f'{pre}_{ep}.npz')),k,p))
    D.append(d)
def score(fn): return [ranking(fn(d),d['answers'])[1] for d in D]
def summ(v,base):
    sel=float(np.mean([x.mean() for x in v[:3]])); dl=np.concatenate(v[3:])-np.concatenate(base[3:])
    ci=paired_ci(dl,D[3:])
    return f"sel {sel:.5f} dsel {sel-float(np.mean([x.mean() for x in base[:3]])):+.5f} ddiag {dl.mean():+.5f} ci [{ci[0]:+.4f},{ci[1]:+.4f}]"
ref=score(lambda d:transform(Z(d['E']+d['lr']),.25,.5))
print('REF sel %.5f diag %.5f'%(np.mean([x.mean() for x in ref[:3]]),np.concatenate(ref[3:]).mean()))
for pre,k in specs:
    key=f'{pre}:{k}'
    for lam in (1.,):
        for mu in (.25,.5,.75,1.):
            print(key,'lam',lam,'mu',mu,summ(score(lambda d,lam=lam,mu=mu:transform(Z(d['E']+lam*d['lr']+mu*d[key]),.25,.5)),ref))
