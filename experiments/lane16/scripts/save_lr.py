import numpy as np, sys, time, os
from sklearn.linear_model import LogisticRegression
R='C:/Users/<local-user>/比賽/ai cup/aicup-go-2026/exp/t1/'
OUT=sys.argv[1]; os.makedirs(OUT,exist_ok=True)
MODELS=('A','C','C2','C3','C4','C5')
def l2(x): return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def means(X,own,valid,n):
    s=np.zeros((n,X.shape[1])); np.add.at(s,own[valid],X[valid]); c=np.bincount(own[valid],minlength=n)
    return s/np.maximum(c[:,None],1)
def load(m,ep,kind):
    base = R+('r1_methods_20261124/lane3/emb/' if m in('A','C','C2','C3') else 'r2_h200_20261124/c45_dl/x/emb/')
    return dict(np.load(base+f'{m}_{kind}/hsl_{ep}.npz'))
for ep in sys.argv[2:]:
    kind='dev' if ep.startswith('v2_e') else 'off'
    hs={m:load(m,ep,kind) for m in MODELS}; h=hs['C']
    for m in hs:
        for k in ('candidate_owner','query_owner','pids','qids'): assert (hs[m][k]==h[k]).all(),(m,k)
    oc,oq=h['candidate_owner'],h['query_owner']
    vc=np.all([hs[m]['candidate_valid'] for m in hs],0); vq=np.all([hs[m]['query_valid'] for m in hs],0)
    n=len(h['pids']); nq=len(h['qids'])
    cat=lambda k: np.concatenate([l2(hs[m][k].astype(np.float64)) for m in MODELS],1)/np.sqrt(len(MODELS))
    Xc,Xq=cat('candidate_residual'),cat('query_residual')
    res={'qids':h['qids'],'pids':h['pids'],'n_invalid_c':int((~vc).sum()),'n_invalid_q':int((~vq).sum())}
    t=time.time()
    for Cv in (5.,10.,20.):
        lr=LogisticRegression(C=Cv,max_iter=1000).fit(Xc[vc],oc[vc])
        lp=lr.predict_log_proba(Xq); full=np.full((len(Xq),n),lp.min()); full[:,lr.classes_]=lp
        S=means(full,oq,vq,nq)
        # queries with no valid games: fill row with 0 (z later -> 0)
        nov=np.bincount(oq[vq],minlength=nq)==0; S[nov]=0
        res[f'lr{int(Cv)}']=S.astype(np.float32); res[f'iters{int(Cv)}']=int(lr.n_iter_.max())
    C=l2(means(Xc,oc,vc,n)); Q=l2(means(Xq,oq,vq,nq)); res['cos']=(Q@C.T).astype(np.float32)
    np.savez(f'{OUT}/cat6_{ep}.npz',**res)
    print(ep,'done',f'{time.time()-t:.0f}s',res['n_invalid_c'],res['n_invalid_q'],[res[f'iters{c}'] for c in (5,10,20)],flush=True)
