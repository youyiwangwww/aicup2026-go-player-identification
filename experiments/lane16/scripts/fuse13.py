"""stack2 + mu*z(new) for file:key specs; also standalone WTop5 of new."""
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
    ep=f'v2_e{i}'; p=dict(np.load(RELEASE/'eval/E2r_pred'/f'pred_{ep}.npz')); g=lambda f,k: Z(reord(dict(np.load(SC+f'{f}_{ep}.npz')),k,p))
    d=dict(answers=p['answers'],group=p['group'],E=Z(p['scores'].astype(float)),lr=g('cat6','lr20'),jf=g('joint','joint_w1.0'),am=g('arcg_fp2mix','arc_W'))
    for f,k in specs: d[f+':'+k]=g(f,k)
    D.append(d)
IS=lambda s: transform(Z(s),.25,.5)
def score(fn): return [ranking(fn(d),d['answers'])[1] for d in D]
base=lambda d: d['E']+d['lr']+.5*d['jf']+.75*d['am']
S2=score(lambda d:IS(base(d)))
for f,k in specs:
    key=f+':'+k; alone=np.mean([x.mean() for x in score(lambda d:d[key])])
    for mu in (.25,.5,1.):
        v=score(lambda d,mu=mu:IS(base(d)+mu*d[key]))
        sel=np.mean([x.mean() for x in v[:3]])-np.mean([x.mean() for x in S2[:3]]); dl=np.concatenate(v[3:])-np.concatenate(S2[3:]); ci=paired_ci(dl,D[3:])
        print(f'{key:22s} alone {alone:.4f} mu {mu}: dsel {sel:+.5f} ddiag {dl.mean():+.5f} ci [{ci[0]:+.4f},{ci[1]:+.4f}]',flush=True)
