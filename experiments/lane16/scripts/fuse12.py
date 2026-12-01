"""Score-level fusion variants vs stack2."""
import sys, numpy as np
from scipy.special import log_softmax
from scipy.stats import rankdata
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
    ep=f'v2_e{i}'; p=dict(np.load(RELEASE/'eval/E2r_pred'/f'pred_{ep}.npz')); g=lambda f,k: Z(reord(dict(np.load(SC+f'{f}_{ep}.npz')),k,p))
    D.append(dict(answers=p['answers'],group=p['group'],N=p['N'],E=Z(p['scores'].astype(float)),lr=g('cat6','lr20'),jf=g('joint','joint_w1.0'),
                  am=g('arcg_fp2mix','arc_W'),a1=g('arcg_fp2','arc_W'),ao=g('arco_fp2opp','arc_W'),ab=g('arcg_fp2big2','arc_W')))
IS=lambda s,t=.25,w=.5: transform(Z(s),t,w)
def score(fn): return [ranking(fn(d),d['answers'])[1] for d in D]
S2=score(lambda d:IS(d['E']+d['lr']+.5*d['jf']+.75*d['am']))
def rep(name,v):
    sel=np.mean([x.mean() for x in v[:3]])-np.mean([x.mean() for x in S2[:3]]); dl=np.concatenate(v[3:])-np.concatenate(S2[3:]); ci=paired_ci(dl,D[3:])
    print(f'{name:38s} dsel {sel:+.5f} ddiag {dl.mean():+.5f} ci [{ci[0]:+.4f},{ci[1]:+.4f}]',flush=True)
W=dict(E=1,lr=1,jf=.5,am=.75)
rk=lambda s: Z(rankdata(s,axis=1))
rep('1 rank-normalized components',score(lambda d:IS(sum(w*rk(d[k]) for k,w in W.items()))))
rep('2a per-component IS, then sum',score(lambda d:Z(sum(w*IS(d[k]) for k,w in W.items()))))
rep('2b per-component IS, sum, IS again',score(lambda d:IS(sum(w*IS(d[k]) for k,w in W.items()))))
for tau in (1.,2.):
    rep(f'3 product of experts tau{tau}',score(lambda d,tau=tau:IS(sum(w*log_softmax(tau*d[k],axis=1) for k,w in W.items()))))
rep('4 bagging stacks (am, a1, ao, ab)',score(lambda d:IS(sum(Z(d['E']+d['lr']+.5*d['jf']+.75*d[a]) for a in ('am','a1','ao','ab')))))
def sink(F,tau=.1,it=50):
    K=np.exp((F-F.max())/tau)
    for _ in range(it):
        K/=K.sum(1,keepdims=True); col=K.sum(0,keepdims=True); K/=np.maximum(col,1.)
    return np.log(K+1e-300)
for lam in (.25,.5):
    rep(f'5 Sinkhorn soft tau0.1 lam{lam}',score(lambda d,lam=lam:(1-lam)*Z(IS(d['E']+d['lr']+.5*d['jf']+.75*d['am']))+lam*Z(sink(Z(IS(d['E']+d['lr']+.5*d['jf']+.75*d['am']))))))
for k1 in (1.5,.7):
    rep(f'6 LR weight x{k1} for N1',score(lambda d,k1=k1:IS(d['E']+np.where((d['N']==1)[:,None],k1,1.)*d['lr']+.5*d['jf']+.75*d['am'])))
for t,w in ((.2,.5),(.3,.5),(.25,.4),(.25,.6)):
    rep(f'7 IS t{t} w{w}',score(lambda d,t=t,w=w:IS(d['E']+d['lr']+.5*d['jf']+.75*d['am'],t,w)))
rep('8 ArcFace-opp only (mu .5) instead of mix',score(lambda d:IS(d['E']+d['lr']+.5*d['jf']+.5*d['ao'])))
