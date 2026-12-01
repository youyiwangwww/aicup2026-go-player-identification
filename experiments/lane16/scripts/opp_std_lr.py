"""Per-pool LR on opponent-side embeddings (separate signal) and LR on standardized cat6."""
import numpy as np, sys, time
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
R='C:/Users/<local-user>/比賽/ai cup/aicup-go-2026/exp/t1/'; L=R+'r1_methods_20261124/'
OUT=sys.argv[1]; MODELS=('A','C','C2','C3','C4','C5'); OPP=('A_opp','C_opp','C2_opp','C3_opp')
def l2(x): return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def means(X,own,valid,n):
    s=np.zeros((n,X.shape[1])); np.add.at(s,own[valid],X[valid]); c=np.bincount(own[valid],minlength=n); return s/np.maximum(c[:,None],1)
def load(m,ep,kind):
    if m.endswith('_opp'): return dict(np.load(L+f'lane1/opp/emb_opp/{m}_{kind}/hsl_{ep}.npz'))
    base=L+'lane3/emb/' if m in('A','C','C2','C3') else R+'r2_h200_20261124/c45_dl/x/emb/'
    return dict(np.load(base+f'{m}_{kind}/hsl_{ep}.npz'))
for ep in sys.argv[2:]:
    kind='dev' if ep.startswith('v2_e') else 'off'
    hs={m:load(m,ep,kind) for m in MODELS+OPP}; h=hs['C']
    for m in hs:
        for k in ('candidate_owner','query_owner','pids','qids'): assert (hs[m][k]==h[k]).all(),(m,k)
    oc,oq=h['candidate_owner'],h['query_owner']; n,nq=len(h['pids']),len(h['qids'])
    vc=np.all([hs[m]['candidate_valid'] for m in hs],0); vq=np.all([hs[m]['query_valid'] for m in hs],0); has=np.bincount(oq[vq],minlength=nq)>0
    def lr(Xc,Xq,C=20.):
        m=LogisticRegression(C=C,max_iter=1000).fit(Xc[vc],oc[vc]); lp=m.predict_log_proba(Xq)
        f=np.full((len(Xq),n),lp.min()); f[:,m.classes_]=lp; S=means(f,oq,vq,nq); S[~has]=0; return S.astype(np.float32)
    cat=lambda ms,k: np.concatenate([l2(hs[m][k].astype(np.float64)) for m in ms],1)/np.sqrt(len(ms))
    t=time.time(); res={'qids':h['qids'],'pids':h['pids']}
    res['opp_lr20']=lr(cat(OPP,'candidate_residual'),cat(OPP,'query_residual'))
    Xc,Xq=cat(MODELS,'candidate_residual'),cat(MODELS,'query_residual')
    sc=StandardScaler().fit(np.concatenate([Xc[vc],Xq[vq]]))
    for C in (0.05,0.2):
        res[f'std_lr{C}']=lr(sc.transform(Xc),sc.transform(Xq),C)
    np.savez(f'{OUT}/oppstd_{ep}.npz',**res); print(ep,'oppstd done',round(time.time()-t),flush=True)
