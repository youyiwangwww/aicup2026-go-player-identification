import numpy as np, sys, time
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
L='C:/Users/<local-user>/比賽/ai cup/aicup-go-2026/exp/t1/r1_methods_20261124/'
R='C:/Users/<local-user>/比賽/ai cup/aicup-go-2026/exp/t1/'
sys.path[:0]=[L+'lane1','C:/Users/<local-user>/比賽/ai cup/aicup-go-2026']
from study import ranking, standardize, RELEASE
from round2 import transform
def adj(s): return transform(standardize(s),.25,.5)
MODELS=('A','C','C2','C3','C4','C5')
def l2(x): return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def means(X,own,valid,n):
    s=np.zeros((n,X.shape[1])); np.add.at(s,own[valid],X[valid]); c=np.bincount(own[valid],minlength=n)
    return s/np.maximum(c[:,None],1)
def load(m,ep):
    if m.endswith('_opp'): return dict(np.load(L+f'lane1/opp/emb_opp/{m}_dev/hsl_{ep}.npz'))
    base = R+('r1_methods_20261124/lane3/emb/' if m in('A','C','C2','C3') else 'r2_h200_20261124/c45_dl/x/emb/')
    return dict(np.load(base+f'{m}_dev/hsl_{ep}.npz'))
for ep in sys.argv[1:]:
    hs={m:load(m,ep) for m in MODELS+('A_opp','C_opp','C2_opp','C3_opp')}; h=hs['C']
    for m in hs:
        for k in ('candidate_owner','query_owner','pids','qids'): assert (hs[m][k]==h[k]).all(),(m,k)
    p=np.load(RELEASE/'eval/E2r_pred'/f'pred_{ep}.npz')
    qi={q:i for i,q in enumerate(h['qids'])}; pi={q:i for i,q in enumerate(h['pids'])}
    qo=[qi[q] for q in p['qids']]; po=[pi[q] for q in p['pids']]; ans=p['answers']; E=standardize(p['scores'].astype(float))
    oc,oq=h['candidate_owner'],h['query_owner']
    vc=np.all([hs[m]['candidate_valid'] for m in hs],0); vq=np.all([hs[m]['query_valid'] for m in hs],0)
    n=len(h['pids']); nq=len(h['qids'])
    def cat(k,ms,wopp=0.):
        parts=[l2(hs[m][k].astype(np.float64))*(wopp if m.endswith('_opp') else 1.) for m in ms]
        return np.concatenate(parts,1)/np.sqrt(len(ms))
    def ev(S,label):
        S=S[np.ix_(qo,po)]
        a=ranking(S,ans)[1].mean(); b=ranking(adj(E+standardize(S)),ans)[1].mean()
        print(ep,label,'alone',round(a,4),'fused',round(b,4),flush=True)
    def lr(Xc,Xq,Cv):
        m=LogisticRegression(C=Cv,max_iter=1000).fit(Xc[vc],oc[vc]); lp=m.predict_log_proba(Xq)
        f=np.full((len(Xq),n),lp.min()); f[:,m.classes_]=lp; return means(f,oq,vq,nq)
    t=time.time()
    Xc,Xq=cat('candidate_residual',MODELS),cat('query_residual',MODELS)
    ev(lr(Xc,Xq,20.),'lr20_cat6')
    for sh in (0.3,0.6):
        lda=LinearDiscriminantAnalysis(solver='lsqr',shrinkage=sh).fit(Xc[vc],oc[vc])
        d=lda.decision_function(Xq); f=np.full((len(Xq),n),d.min()); f[:,lda.classes_]=d
        ev(means(f,oq,vq,nq),f'lda_sh{sh}')
    for w in (0.5,1.0):
        ms=MODELS+('A_opp','C_opp','C2_opp','C3_opp')
        ev(lr(cat('candidate_residual',ms,w),cat('query_residual',ms,w),20.),f'lr20_cat6+opp{w}')
    print(ep,'time',round(time.time()-t),flush=True)
