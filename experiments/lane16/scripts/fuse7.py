"""Evaluate new signals against STACK = z(E)+z(lr20)+0.5z(jf)+0.75z(arcfp2W) (and vs galLR REF).
args: file:key:mode  where mode=add (STACK + mu*z(new)) or rep (replace lr20 by new in STACK)"""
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
    g=lambda f,k: Z(reord(dict(np.load(SC+f'{f}_{ep}.npz')),k,p))
    d=dict(answers=p['answers'],group=p['group'],E=Z(p['scores'].astype(float)),lr=g('cat6','lr20'),jf=g('joint','joint_w1.0'),af=g('arcg_fp2','arc_W'))
    for f,k,_ in specs: d[f'{f}:{k}']=g(f,k)
    D.append(d)
def score(fn): return [ranking(fn(d),d['answers'])[1] for d in D]
def summ(v,base):
    sel=float(np.mean([x.mean() for x in v[:3]])); dl=np.concatenate(v[3:])-np.concatenate(base[3:]); ci=paired_ci(dl,D[3:])
    return f"sel {sel:.5f} dsel {sel-float(np.mean([x.mean() for x in base[:3]])):+.5f} ddiag {dl.mean():+.5f} ci [{ci[0]:+.4f},{ci[1]:+.4f}]"
st=lambda d,extra=0,lr=None: transform(Z(d['E']+(d['lr'] if lr is None else lr)+.5*d['jf']+.75*d['af']+extra),.25,.5)
REF=score(lambda d:transform(Z(d['E']+d['lr']),.25,.5)); STK=score(st)
print('STACK vs galLR', summ(STK,REF))
for f,k,mode in specs:
    key=f'{f}:{k}'
    if mode=='add':
        for mu in (.25,.5,1.): print(key,'add',mu,'vsSTACK',summ(score(lambda d,mu=mu:st(d,mu*d[key])),STK))
    else:
        print(key,'rep vsSTACK',summ(score(lambda d:st(d,lr=d[key])),STK))
        print(key,'rep-in-galLR vsREF',summ(score(lambda d:transform(Z(d['E']+d[key]),.25,.5)),REF))
