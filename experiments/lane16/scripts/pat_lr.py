"""Joint per-pool LR on cat6 + 1.0*fp2svd + wp*pattern svd (C=20)."""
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
    fp=dict(np.load(f'{OUT}/fp2svd_{ep}.npz')); pt=dict(np.load(f'{OUT}/patsvd_{ep}.npz'))
    for z in (fp,pt): assert (z['qids']==h['qids']).all() and (z['pids']==h['pids']).all()
    res={'qids':h['qids'],'pids':h['pids']}; t=time.time()
    for wp,wf in ((0.7,1.0),(1.0,0.0)):
        bc=[l2(hs[m]['candidate_residual'].astype(np.float64)) for m in MODELS]+[wf*l2(fp['candidate'].astype(np.float64)),wp*l2(pt['candidate'].astype(np.float64))]
        bq=[l2(hs[m]['query_residual'].astype(np.float64)) for m in MODELS]+[wf*l2(fp['query'].astype(np.float64)),wp*l2(pt['query'].astype(np.float64))]
        Xc=np.concatenate(bc,1)/np.sqrt(6+wf*wf+wp*wp); Xq=np.concatenate(bq,1)/np.sqrt(6+wf*wf+wp*wp)
        m=LogisticRegression(C=20.,max_iter=1000).fit(Xc[vc],oc[vc]); lp=m.predict_log_proba(Xq)
        f=np.full((len(Xq),n),lp.min()); f[:,m.classes_]=lp; S=means(f,oq,vq,nq); S[~has]=0; res[f'pat{wp}_fp{wf}']=S.astype(np.float32)
    C=l2(means(l2(pt['candidate'].astype(np.float64)),oc,vc,n)); Q=l2(means(l2(pt['query'].astype(np.float64)),oq,vq,nq)); res['pat_cos']=(Q@C.T).astype(np.float32)
    np.savez(f'{OUT}/patlr_{ep}.npz',**res); print(ep,'patlr done',round(time.time()-t),flush=True)
