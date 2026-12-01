import numpy as np, sys, time, os
from sklearn.linear_model import LogisticRegression
R='C:/Users/<local-user>/比賽/ai cup/aicup-go-2026/exp/t1/'
OUT=sys.argv[1]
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
    fp=dict(np.load(f'{OUT}/fp2svd_{ep}.npz'))
    assert (fp['qids']==h['qids']).all() and (fp['pids']==h['pids']).all()
    oc,oq=h['candidate_owner'],h['query_owner']
    vc=np.all([hs[m]['candidate_valid'] for m in hs],0); vq=np.all([hs[m]['query_valid'] for m in hs],0)
    n=len(h['pids']); nq=len(h['qids'])
    def lr(Xc,Xq,Cv=20.):
        m=LogisticRegression(C=Cv,max_iter=1000).fit(Xc[vc],oc[vc]); lp=m.predict_log_proba(Xq)
        f=np.full((len(Xq),n),lp.min()); f[:,m.classes_]=lp; S=means(f,oq,vq,nq); S[np.bincount(oq[vq],minlength=nq)==0]=0; return S.astype(np.float32)
    hc=[l2(hs[m]['candidate_residual'].astype(np.float64)) for m in MODELS]; hq=[l2(hs[m]['query_residual'].astype(np.float64)) for m in MODELS]
    fc,fq=l2(fp['candidate'].astype(np.float64)),l2(fp['query'].astype(np.float64))
    res={'qids':h['qids'],'pids':h['pids']}; t=time.time()
    res['fp2_lr20']=lr(fc,fq,20.)
    for w in (0.5,1.0):
        res[f'joint_w{w}']=lr(np.concatenate(hc+[w*fc],1)/np.sqrt(6+w*w),np.concatenate(hq+[w*fq],1)/np.sqrt(6+w*w))
    C=l2(means(fc,oc,vc,n)); Q=l2(means(fq,oq,vq,nq)); res['fp2_cos']=(Q@C.T).astype(np.float32)
    np.savez(f'{OUT}/joint_{ep}.npz',**res); print(ep,'joint done',round(time.time()-t),flush=True)
