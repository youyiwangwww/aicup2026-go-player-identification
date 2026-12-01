"""stack2 + mu * z(mean of z(cos) over C2..C5 rebuilt seeds) [and variant with A, C too]."""
import sys, numpy as np
L='C:/Users/<local-user>/比賽/ai cup/aicup-go-2026/exp/t1/r1_methods_20261124/'; R='C:/Users/<local-user>/比賽/ai cup/aicup-go-2026/exp/t1/'
sys.path[:0]=[L+'lane1','C:/Users/<local-user>/比賽/ai cup/aicup-go-2026']
from study import ranking, paired_ci, standardize as Z, RELEASE
from round2 import transform
SC=L+'lane16/scores/'
def l2(x): return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def means(X,own,valid,n):
    s=np.zeros((n,X.shape[1])); np.add.at(s,own[valid],X[valid]); c=np.bincount(own[valid],minlength=n); return s/np.maximum(c[:,None],1)
def reord(src,k,t):
    a=[{v:i for i,v in enumerate(src['qids'])}[q] for q in t['qids']]; b=[{v:i for i,v in enumerate(src['pids'])}[p] for p in t['pids']]
    return src[k][np.ix_(a,b)].astype(float)
def cosz(m,ep,p):
    h=dict(np.load((L+'lane3/emb/' if m in('A','C','C2','C3') else R+'r2_h200_20261124/c45_dl/x/emb/')+f'{m}_dev/hsl_{ep}.npz'))
    n,nq=len(h['pids']),len(h['qids'])
    C=l2(means(h['candidate_residual'].astype(np.float64),h['candidate_owner'],h['candidate_valid'],n)); Q=l2(means(h['query_residual'].astype(np.float64),h['query_owner'],h['query_valid'],nq))
    return Z(reord({'qids':h['qids'],'pids':h['pids'],'s':Q@C.T},'s',p))
D=[]
for i in range(5):
    ep=f'v2_e{i}'; p=dict(np.load(RELEASE/'eval/E2r_pred'/f'pred_{ep}.npz')); g=lambda f,k: Z(reord(dict(np.load(SC+f'{f}_{ep}.npz')),k,p))
    d=dict(answers=p['answers'],group=p['group'],E=Z(p['scores'].astype(float)),lr=g('cat6','lr20'),jf=g('joint','joint_w1.0'),am=g('arcg_fp2mix','arc_W'))
    d['seeds']=Z(sum(cosz(m,ep,p) for m in ('C2','C3','C4','C5'))); d['all6']=Z(sum(cosz(m,ep,p) for m in ('A','C','C2','C3','C4','C5')))
    D.append(d)
def score(fn): return [ranking(fn(d),d['answers'])[1] for d in D]
S2=score(lambda d:transform(Z(d['E']+d['lr']+.5*d['jf']+.75*d['am']),.25,.5))
for key in ('seeds','all6'):
    for mu in (.25,.5,1.):
        v=score(lambda d,mu=mu,key=key:transform(Z(d['E']+d['lr']+.5*d['jf']+.75*d['am']+mu*d[key]),.25,.5))
        sel=np.mean([x.mean() for x in v[:3]])-np.mean([x.mean() for x in S2[:3]]); dl=np.concatenate(v[3:])-np.concatenate(S2[3:]); ci=paired_ci(dl,D[3:])
        print(f'{key} mu {mu}: dsel {sel:+.5f} ddiag {dl.mean():+.5f} ci [{ci[0]:+.4f},{ci[1]:+.4f}] (vs stack2)')
