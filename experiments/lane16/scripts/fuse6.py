"""Combos: z(E2r) + a*z(lr20) + b*z(jointfp2) + mu*z(arc_fp2_W) [+ nu*z(arc_s5_W)] -> method 1."""
import sys, itertools, numpy as np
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
    g=lambda f,k: Z(reord(dict(np.load(SC+f'{f}_{ep}.npz')),k,p))
    D.append(dict(answers=p['answers'],group=p['group'],N=p['N'],color=p['color'],E=Z(p['scores'].astype(float)),
        lr=g('cat6','lr20'),jf=g('joint','joint_w1.0'),af=g('arcg_fp2','arc_W'),a5=g('arcg_s5','arc_W')))
def score(fn): return [ranking(fn(d),d['answers'])[1] for d in D]
def summ(v,base):
    sel=float(np.mean([x.mean() for x in v[:3]])); dl=np.concatenate(v[3:])-np.concatenate(base[3:]); ci=paired_ci(dl,D[3:])
    return sel-float(np.mean([x.mean() for x in base[:3]])), dl.mean(), ci
ref=score(lambda d:transform(Z(d['E']+d['lr']),.25,.5))
rows=[]
for a,b,mu,nu in itertools.product((0,.5,1),(0,.5,1),(0,.5,.75),(0,.5)):
    if a==0 and b==0: continue
    v=score(lambda d,a=a,b=b,mu=mu,nu=nu:transform(Z(d['E']+a*d['lr']+b*d['jf']+mu*d['af']+nu*d['a5']),.25,.5))
    ds,dd,ci=summ(v,ref); rows.append((ds,dd,ci,a,b,mu,nu))
rows.sort(key=lambda r:-r[0])
for ds,dd,ci,a,b,mu,nu in rows[:12]:
    print(f'lr {a} jf {b} arcfp2 {mu} arcs5 {nu}: dsel {ds:+.5f} ddiag {dd:+.5f} ci [{ci[0]:+.4f},{ci[1]:+.4f}]')
