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
for ep in sys.argv[2:]:
  for m in sys.argv[1].split(','):
    base = R+('r1_methods_20261124/lane3/emb/' if m in('A','C','C2','C3') else 'r2_h200_20261124/c45_dl/x/emb/')
    h=dict(np.load(base+f'{m}_dev/hsl_{ep}.npz'))
    p=np.load(R+f'r2_rebuild_e8_20261123/release/eval/E2r_pred/pred_{ep}.npz')
    qi={q:i for i,q in enumerate(h['qids'])}; pi={q:i for i,q in enumerate(h['pids'])}
    qord=[qi[q] for q in p['qids']]; pord=[pi[q] for q in p['pids']]; ans=p['answers']
    Xc,oc,vc=h['candidate_residual'].astype(np.float64),h['candidate_owner'],h['candidate_valid']
    Xq,oq,vq=h['query_residual'].astype(np.float64),h['query_owner'],h['query_valid']
    n=len(h['pids']); nq=len(h['qids'])
    def sc(Xc,Xq):
        C=l2(means(Xc,oc,vc,n)); Q=l2(means(Xq,oq,vq,nq)); return (Q@C.T)[np.ix_(qord,pord)]
    out={'cos':wtop5(sc(Xc,Xq),ans)}
    # gallery WCCN
    mu=means(Xc,oc,vc,n); Wd=Xc[vc]-mu[oc[vc]]; W=Wd.T@Wd/(vc.sum()-n)
    for a in (0.2,0.5):
        Ws=(1-a)*W+a*np.trace(W)/W.shape[0]*np.eye(W.shape[0]); ev,U=np.linalg.eigh(Ws); T=U/np.sqrt(ev)
        gm=Xc[vc].mean(0)
        out[f'wccn{a}']=wtop5(sc((Xc-gm)@T,(Xq-gm)@T),ans)
    # gallery LR
    t=time.time()
    Xn=l2(Xc[vc]); 
    for Cv in (0.3,3.0):
        lr=LogisticRegression(C=Cv,max_iter=300).fit(Xn,oc[vc])
        lp=lr.predict_log_proba(l2(Xq)); # (1100,600) classes = sorted owners
        cls=lr.classes_; full=np.full((len(Xq),n),lp.min()); full[:,cls]=lp
        S=means(full,oq,vq,nq)[np.ix_(qord,pord)]
        out[f'lr{Cv}']=wtop5(S,ans)
    print(ep,m,{k:round(v,4) for k,v in out.items()},f'{time.time()-t:.0f}s',flush=True)
