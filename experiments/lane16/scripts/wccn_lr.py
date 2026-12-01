"""Gallery WCCN whitening (pool's own candidates, shrinkage a) of cat6, row L2, then LR."""
import numpy as np, sys, time
from sklearn.linear_model import LogisticRegression
R='C:/Users/<local-user>/比賽/ai cup/aicup-go-2026/exp/t1/'; L=R+'r1_methods_20261124/'
OUT=sys.argv[1]; MODELS=('A','C','C2','C3','C4','C5')
def l2(x): return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def means(X,own,valid,n):
    s=np.zeros((n,X.shape[1])); np.add.at(s,own[valid],X[valid]); c=np.bincount(own[valid],minlength=n); return s/np.maximum(c[:,None],1)
for ep in sys.argv[2:]:
    kind='dev' if ep.startswith('v2_e') else 'off'
    hs={m:dict(np.load((L+'lane3/emb/' if m in('A','C','C2','C3') else R+'r2_h200_20261124/c45_dl/x/emb/')+f'{m}_{kind}/hsl_{ep}.npz')) for m in MODELS}
    h=hs['C']; oc,oq=h['candidate_owner'],h['query_owner']; n,nq=len(h['pids']),len(h['qids'])
    vc=np.all([hs[m]['candidate_valid'] for m in hs],0); vq=np.all([hs[m]['query_valid'] for m in hs],0); has=np.bincount(oq[vq],minlength=nq)>0
    Xc=np.concatenate([l2(hs[m]['candidate_residual'].astype(np.float64)) for m in MODELS],1)/np.sqrt(6)
    Xq=np.concatenate([l2(hs[m]['query_residual'].astype(np.float64)) for m in MODELS],1)/np.sqrt(6)
    mu=means(Xc,oc,vc,n); Dw=Xc[vc]-mu[oc[vc]]; W=Dw.T@Dw/(vc.sum()-n); gm=Xc[vc].mean(0)
    res={'qids':h['qids'],'pids':h['pids']}; t=time.time()
    for a in (0.3,0.6):
        Ws=(1-a)*W+a*np.trace(W)/W.shape[0]*np.eye(W.shape[0]); ev,U=np.linalg.eigh(Ws); T=U/np.sqrt(ev)
        Zc=l2((Xc-gm)@T); Zq=l2((Xq-gm)@T)
        for C in (10.,20.):
            m=LogisticRegression(C=C,max_iter=1000).fit(Zc[vc],oc[vc]); lp=m.predict_log_proba(Zq)
            f=np.full((len(Zq),n),lp.min()); f[:,m.classes_]=lp; S=means(f,oq,vq,nq); S[~has]=0; res[f'w{a}_C{int(C)}']=S.astype(np.float32)
    np.savez(f'{OUT}/wccnlr_{ep}.npz',**res); print(ep,'wccnlr done',round(time.time()-t),flush=True)
