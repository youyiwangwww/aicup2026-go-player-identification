"""Stack with alternative ArcFace term: z(E)+z(lr20)+0.5z(jf)+mu*z(ARC) where ARC is one tag or the mean of several tags."""
import sys, numpy as np
L='C:/Users/<local-user>/比賽/ai cup/aicup-go-2026/exp/t1/r1_methods_20261124/'
sys.path[:0]=[L+'lane1','C:/Users/<local-user>/比賽/ai cup/aicup-go-2026']
from study import ranking, paired_ci, standardize as Z, RELEASE
from round2 import transform
SC=L+'lane16/scores/'
def reord(src,k,t):
    a=[{v:i for i,v in enumerate(src['qids'])}[q] for q in t['qids']]; b=[{v:i for i,v in enumerate(src['pids'])}[p] for p in t['pids']]
    return src[k][np.ix_(a,b)].astype(float)
variants=[v.split('+') for v in sys.argv[1:]]  # e.g. arcg_fp2 arcg_fp2+arcg_fp2s10
tags=sorted({t for v in variants for t in v}|{'arcg_fp2'})
splitk=lambda t:(t.split('@')+['arc_W'])[:2]
D=[]
for i in range(5):
    ep=f'v2_e{i}'; p=dict(np.load(RELEASE/'eval/E2r_pred'/f'pred_{ep}.npz'))
    g=lambda f,k: Z(reord(dict(np.load(SC+f'{f}_{ep}.npz')),k,p))
    d=dict(answers=p['answers'],group=p['group'],E=Z(p['scores'].astype(float)),lr=g('cat6','lr20'),jf=g('joint','joint_w1.0'))
    for t in tags: d[t]=g(*splitk(t))
    D.append(d)
def score(fn): return [ranking(fn(d),d['answers'])[1] for d in D]
def summ(v,base):
    sel=float(np.mean([x.mean() for x in v[:3]])); dl=np.concatenate(v[3:])-np.concatenate(base[3:]); ci=paired_ci(dl,D[3:])
    return f"sel {sel:.5f} dsel {sel-float(np.mean([x.mean() for x in base[:3]])):+.5f} diag {np.concatenate(v[3:]).mean():.5f} ddiag {dl.mean():+.5f} ci [{ci[0]:+.4f},{ci[1]:+.4f}]"
REF=score(lambda d:transform(Z(d['E']+d['lr']),.25,.5))
STK=score(lambda d:transform(Z(d['E']+d['lr']+.5*d['jf']+.75*d['arcg_fp2']),.25,.5))
print('STACK vs galLR',summ(STK,REF))
for v in variants:
    for mu in (.5,.75,1.):
        s=score(lambda d,mu=mu,v=v:transform(Z(d['E']+d['lr']+.5*d['jf']+mu*Z(sum(d[t] for t in v))),.25,.5))
        print('+'.join(v),mu,'vsGalLR',summ(s,REF),'| vsSTACK ddiag',f"{(np.concatenate(s[3:])-np.concatenate(STK[3:])).mean():+.5f}")
