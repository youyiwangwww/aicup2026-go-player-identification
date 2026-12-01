"""Per-pool gallery LR on hashed fp2 opening tokens (sparse)."""
import sys, time, hashlib, numpy as np, os
from pathlib import Path
from scipy import sparse
from sklearn.linear_model import LogisticRegression
ROOT=Path('C:/Users/<local-user>/比賽/ai cup/aicup-go-2026'); sys.path.insert(0,str(ROOT))
from src.t1_player_id.r1_research.opp_probe import tokens, read_csv, color
OUT=sys.argv[1]; os.makedirs(OUT,exist_ok=True)
SIM=ROOT/'.r1-worktree/exp/t1/r1_research/sims'; OFF=ROOT/'exp/t1/official_input_v2_20261108/tests'
DIM=1<<17
def h(t): return int.from_bytes(hashlib.blake2b(t.encode(),digest_size=8).digest(),'little')%DIM
def rows(games):
    ind,ptr=[],[0]
    for sgf,c in games:
        ind.extend(sorted({h(t) for t in tokens(sgf,c)})); ptr.append(len(ind))
    return sparse.csr_matrix((np.ones(len(ind)),ind,ptr),shape=(len(games),DIM))
for ep in sys.argv[2:]:
    t=time.time()
    if ep.startswith('v2_e'): cf,qf=SIM/ep/'candidates.csv',SIM/ep/'questions.csv'
    else:
        tag={'pub2':'public','priv2':'private'}[ep]
        cf,qf=OFF/f'player_identification_candidates2_{tag}.csv',OFF/f'player_identification_test2_{tag}.csv'
    cand=read_csv(cf); ques=read_csv(qf)
    pids=sorted({r['player_id'] for r in cand}); pos={p:i for i,p in enumerate(pids)}
    oc=np.array([pos[r['player_id']] for r in cand]); cg=[(r['sgf_content'],color(r['color'])) for r in cand]
    qids=[r['question_id'] for r in ques]; qg=[]; oq=[]
    for i,r in enumerate(ques):
        for j in range(1,int(r['num_games'])+1): qg.append((r[f'sgf_{j}'],color(r[f'color_{j}']))); oq.append(i)
    oq=np.array(oq)
    Xc=rows(cg); Xq=rows(qg)
    df=np.asarray((Xc.sum(0)+Xq.sum(0))).ravel(); N=Xc.shape[0]+Xq.shape[0]
    idf=np.log((1+N)/(1+df))+1; D=sparse.diags(idf)
    def norm(X):
        X=(X@D).tocsr(); nr=np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()); return sparse.diags(1/np.maximum(nr,1e-12))@X
    Xc,Xq=norm(Xc),norm(Xq)
    n,nq=len(pids),len(qids)
    def owner_mean(M,own,k):
        s=np.zeros((k,M.shape[1])); np.add.at(s,own,M); return s/np.maximum(np.bincount(own,minlength=k)[:,None],1)
    res={'qids':np.array(qids),'pids':np.array(pids)}
    Cp=sparse.csr_matrix(owner_mean(Xc.toarray() if False else None,oc,n)) if False else None
    # prototype cos
    Pc=(sparse.csr_matrix((np.ones(len(oc)),(oc,np.arange(len(oc)))),shape=(n,len(oc)))@Xc)
    Pq=(sparse.csr_matrix((np.ones(len(oq)),(oq,np.arange(len(oq)))),shape=(nq,len(oq)))@Xq)
    def l2s(X): nr=np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()); return sparse.diags(1/np.maximum(nr,1e-12))@X
    res['cos']=(l2s(Pq)@l2s(Pc).T).toarray().astype(np.float32)
    for Cv in (10.,50.):
        lr=LogisticRegression(C=Cv,max_iter=300).fit(Xc,oc)
        lp=lr.predict_log_proba(Xq); f=np.full((len(qg),n),lp.min()); f[:,lr.classes_]=lp
        res[f'lr{int(Cv)}']=owner_mean(f,oq,nq).astype(np.float32)
    np.savez(f'{OUT}/fp2_{ep}.npz',**res)
    print(ep,'fp2 done',round(time.time()-t),'s nnz/game',round(Xc.nnz/Xc.shape[0]),flush=True)
