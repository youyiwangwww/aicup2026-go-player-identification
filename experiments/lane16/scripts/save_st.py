"""Self-training: gallery LR -> pseudo-label most confident questions (by fused M1-style score) -> refit."""
import numpy as np, sys, time, os
from sklearn.linear_model import LogisticRegression
R='C:/Users/<local-user>/比賽/ai cup/aicup-go-2026/exp/t1/'
OUT=sys.argv[1]; Cv=float(sys.argv[2]); FRAC=float(sys.argv[3])
MODELS=('A','C','C2','C3','C4','C5')
def l2(x): return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def means(X,own,valid,n):
    s=np.zeros((n,X.shape[1])); np.add.at(s,own[valid],X[valid]); c=np.bincount(own[valid],minlength=n)
    return s/np.maximum(c[:,None],1)
def load(m,ep,kind):
    base = R+('r1_methods_20261124/lane3/emb/' if m in('A','C','C2','C3') else 'r2_h200_20261124/c45_dl/x/emb/')
    return dict(np.load(base+f'{m}_{kind}/hsl_{ep}.npz'))
def z(s): sd=s.std(1,keepdims=True); return (s-s.mean(1,keepdims=True))/np.where(sd>0,sd,1)
for ep in sys.argv[4:]:
    kind='dev' if ep.startswith('v2_e') else 'off'
    hs={m:load(m,ep,kind) for m in MODELS}; h=hs['C']
    oc,oq=h['candidate_owner'],h['query_owner']
    vc=np.all([hs[m]['candidate_valid'] for m in hs],0); vq=np.all([hs[m]['query_valid'] for m in hs],0)
    n=len(h['pids']); nq=len(h['qids'])
    cat=lambda k: np.concatenate([l2(hs[m][k].astype(np.float64)) for m in MODELS],1)/np.sqrt(len(MODELS))
    Xc,Xq=cat('candidate_residual'),cat('query_residual')
    prev=dict(np.load(f'{OUT}/cat6_{ep}.npz'))
    S0=prev[f'lr{int(Cv)}'].astype(float)
    # confidence = margin between top1 and top2 of row-z score
    zs=z(S0); srt=np.sort(zs,1); margin=srt[:,-1]-srt[:,-2]; top=zs.argmax(1)
    has=np.bincount(oq[vq],minlength=nq)>0
    k=int(FRAC*nq); chosen=np.argsort(-np.where(has,margin,-np.inf))[:k]
    sel=np.isin(oq,chosen)&vq
    X2=np.concatenate([Xc[vc],Xq[sel]]); y2=np.concatenate([oc[vc],top[oq[sel]]])
    t=time.time()
    lr=LogisticRegression(C=Cv,max_iter=1000).fit(X2,y2)
    lp=lr.predict_log_proba(Xq); full=np.full((len(Xq),n),lp.min()); full[:,lr.classes_]=lp
    S=means(full,oq,vq,nq); S[~has]=0
    np.savez(f'{OUT}/st_{int(Cv)}_{FRAC}_{ep}.npz',qids=h['qids'],pids=h['pids'],st=S.astype(np.float32))
    print(ep,'st done',f'{time.time()-t:.0f}s',flush=True)
