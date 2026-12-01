"""Per-pool small models on cat6: kNN soft vote, per-candidate diagonal Gaussian (PCA128), LinearSVC OvR."""
import numpy as np, sys, time
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
R='C:/Users/<local-user>/比賽/ai cup/aicup-go-2026/exp/t1/'; L=R+'r1_methods_20261124/'
OUT=sys.argv[1]; WHAT=sys.argv[2].split(','); MODELS=('A','C','C2','C3','C4','C5')
def l2(x): return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def means(X,own,valid,n):
    s=np.zeros((n,X.shape[1])); np.add.at(s,own[valid],X[valid]); c=np.bincount(own[valid],minlength=n); return s/np.maximum(c[:,None],1)
for ep in sys.argv[3:]:
    kind='dev' if ep.startswith('v2_e') else 'off'
    hs={m:dict(np.load((L+'lane3/emb/' if m in('A','C','C2','C3') else R+'r2_h200_20261124/c45_dl/x/emb/')+f'{m}_{kind}/hsl_{ep}.npz')) for m in MODELS}
    h=hs['C']; oc,oq=h['candidate_owner'],h['query_owner']; n,nq=len(h['pids']),len(h['qids'])
    vc=np.all([hs[m]['candidate_valid'] for m in hs],0); vq=np.all([hs[m]['query_valid'] for m in hs],0); has=np.bincount(oq[vq],minlength=nq)>0
    Xc=np.concatenate([l2(hs[m]['candidate_residual'].astype(np.float64)) for m in MODELS],1)/np.sqrt(6)
    Xq=np.concatenate([l2(hs[m]['query_residual'].astype(np.float64)) for m in MODELS],1)/np.sqrt(6)
    res={'qids':h['qids'],'pids':h['pids']}; t=time.time()
    if 'knn' in WHAT:
        S=l2(Xq)@l2(Xc[vc]).T; own=oc[vc]
        for tau in (0.03,0.06):
            E=np.exp((S-S.max(1,keepdims=True))/tau); per=np.zeros((len(Xq),n))
            for c in range(n): per[:,c]=E[:,own==c].sum(1)
            G=np.log(per+1e-300); Q=means(G,oq,vq,nq); Q[~has]=0; res[f'knn{tau}']=Q.astype(np.float32)
    if 'gauss' in WHAT:
        pca=PCA(128,random_state=0).fit(np.concatenate([Xc[vc],Xq[vq]])); Pc=pca.transform(Xc); Pq=pca.transform(Xq)
        pool_var=Pc[vc].var(0)
        for kap in (5.,20.):
            ll=np.zeros((len(Pq),n))
            for c in range(n):
                g=Pc[vc&(oc==c)]; mu=g.mean(0); var=(len(g)*g.var(0)+kap*pool_var)/(len(g)+kap)
                ll[:,c]=-0.5*(((Pq-mu)**2)/var+np.log(var)).sum(1)
            Q=means(ll,oq,vq,nq); Q[~has]=0; res[f'gauss{int(kap)}']=Q.astype(np.float32)
    if 'svm' in WHAT:
        sv=LinearSVC(C=0.5,max_iter=2000).fit(Xc[vc],oc[vc]); d=sv.decision_function(Xq)
        f=np.full((len(Xq),n),d.min()); f[:,sv.classes_]=d; Q=means(f,oq,vq,nq); Q[~has]=0; res['svm']=Q.astype(np.float32)
    np.savez(f'{OUT}/small_{"_".join(WHAT)}_{ep}.npz',**res); print(ep,WHAT,'done',round(time.time()-t),flush=True)
