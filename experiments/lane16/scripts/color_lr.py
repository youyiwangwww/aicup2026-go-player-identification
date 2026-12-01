import numpy as np, sys, time
from sklearn.linear_model import LogisticRegression
R='C:/Users/<local-user>/比賽/ai cup/aicup-go-2026/exp/t1/'
OUT=sys.argv[1]; MODELS=('A','C','C2','C3','C4','C5')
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
    oc,oq=h['candidate_owner'],h['query_owner']
    vc=np.all([hs[m]['candidate_valid'] for m in hs],0); vq=np.all([hs[m]['query_valid'] for m in hs],0)
    n=len(h['pids']); nq=len(h['qids'])
    cc,qc=h['candidate_color'],h['query_color']
    Xc=np.concatenate([l2(hs[m]['candidate_residual'].astype(np.float64)) for m in MODELS],1)/np.sqrt(6)
    Xq=np.concatenate([l2(hs[m]['query_residual'].astype(np.float64)) for m in MODELS],1)/np.sqrt(6)
    res={'qids':h['qids'],'pids':h['pids'],'colors':np.unique(cc)}
    t=time.time()
    for g in (0.5,1.0):
        def aug(X,c):
            u=np.unique(cc); b=(c==u[0])[:,None]; w=(c==u[1])[:,None]
            return np.concatenate([X, g*X*b, g*X*w],1)/np.sqrt(1+g*g)
        m=LogisticRegression(C=20.,max_iter=1000).fit(aug(Xc,cc)[vc],oc[vc]); lp=m.predict_log_proba(aug(Xq,qc))
        f=np.full((len(Xq),n),lp.min()); f[:,m.classes_]=lp; S=means(f,oq,vq,nq); S[np.bincount(oq[vq],minlength=nq)==0]=0
        res[f'col{g}']=S.astype(np.float32)
    np.savez(f'{OUT}/color_{ep}.npz',**res); print(ep,'color done',round(time.time()-t),np.unique(cc),flush=True)
