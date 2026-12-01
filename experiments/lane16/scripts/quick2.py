import numpy as np, sys, time
from sklearn.linear_model import LogisticRegression
R='C:/Users/<local-user>/比賽/ai cup/aicup-go-2026/exp/t1/'
def l2(x): return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def wtop5(S,ans):
    a=S[np.arange(len(S)),ans]; r=(S>a[:,None]).sum(1)
    return np.where(r<5,np.exp(-r),0.).mean()
def means(X,own,valid,n):
    s=np.zeros((n,X.shape[1])); np.add.at(s,own[valid],X[valid]); c=np.bincount(own[valid],minlength=n)
    return s/np.maximum(c[:,None],1)
def load(m,ep):
    base = R+('r1_methods_20261124/lane3/emb/' if m in('A','C','C2','C3') else 'r2_h200_20261124/c45_dl/x/emb/')
    return dict(np.load(base+f'{m}_dev/hsl_{ep}.npz'))
for ep in sys.argv[1:]:
    hs={m:load(m,ep) for m in ('A','C','C2','C3','C4','C5')}
    h=hs['C']
    for m in hs: 
        assert (hs[m]['candidate_owner']==h['candidate_owner']).all() and (hs[m]['query_owner']==h['query_owner']).all()
    p=np.load(R+f'r2_rebuild_e8_20261123/release/eval/E2r_pred/pred_{ep}.npz')
    qi={q:i for i,q in enumerate(h['qids'])}; pi={q:i for i,q in enumerate(h['pids'])}
    qord=[qi[q] for q in p['qids']]; pord=[pi[q] for q in p['pids']]; ans=p['answers']
    oc,oq=h['candidate_owner'],h['query_owner']
    vc=np.all([hs[m]['candidate_valid'] for m in hs],0); vq=np.all([hs[m]['query_valid'] for m in hs],0)
    n=len(h['pids']); nq=len(h['qids'])
    out={'E2r':wtop5(p['scores'],ans)}
    def lr_score(Xc,Xq,Cv):
        lr=LogisticRegression(C=Cv,max_iter=500).fit(Xc[vc],oc[vc])
        lp=lr.predict_log_proba(Xq); full=np.full((len(Xq),n),lp.min()); full[:,lr.classes_]=lp
        return means(full,oq,vq,nq)[np.ix_(qord,pord)]
    t=time.time()
    for Cv in (3.,10.,30.):
        out[f'C_lr{Cv}']=wtop5(lr_score(l2(hs['C']['candidate_residual']),l2(hs['C']['query_residual']),Cv),ans)
    cat=lambda k: np.concatenate([l2(hs[m][k].astype(np.float64)) for m in hs],1)/np.sqrt(len(hs))
    for Cv in (3.,10.):
        out[f'cat6_lr{Cv}']=wtop5(lr_score(cat('candidate_residual'),cat('query_residual'),Cv),ans)
    # plain cos of concatenation
    C=l2(means(cat('candidate_residual'),oc,vc,n)); Q=l2(means(cat('query_residual'),oq,vq,nq))
    out['cat6_cos']=wtop5((Q@C.T)[np.ix_(qord,pord)],ans)
    print(ep,{k:round(float(v),4) for k,v in out.items()},f'{time.time()-t:.0f}s',flush=True)
