"""cat6 + w * game-metadata block (HD one-hot, length bins, color) -> per-pool LR (C=20)."""
import sys, time, re, csv, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
ROOT=Path('C:/Users/<local-user>/比賽/ai cup/aicup-go-2026'); R=ROOT/'exp/t1'; L=R/'r1_methods_20261124'
csv.field_size_limit(10**9)
SIM=ROOT/'.r1-worktree/exp/t1/r1_research/sims'; OFF=R/'official_input_v2_20261108/tests'
OUT=sys.argv[1]; MODELS=('A','C','C2','C3','C4','C5')
MOVE=re.compile(r';\s*[BW]\[[a-s]{0,2}\]'); HD=re.compile(r'\bHD\[(\d+)\]')
EDGES=[0,120,160,190,215,240,265,300,10**9]
def l2(x): return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def means(X,own,valid,n):
    s=np.zeros((n,X.shape[1])); np.add.at(s,own[valid],X[valid]); c=np.bincount(own[valid],minlength=n); return s/np.maximum(c[:,None],1)
def meta(sgf,color):
    hd=HD.search(sgf); hd=int(hd.group(1)) if hd else 0; n=len(MOVE.findall(sgf))
    v=np.zeros(2+8+2); v[min(hd,1)]=1; v[2+np.searchsorted(EDGES,n,side='right')-1]=1; v[10+(0 if color=='B' else 1)]=1
    return v/np.sqrt(3)
for ep in sys.argv[2:]:
    kind='dev' if ep.startswith('v2_e') else 'off'
    if kind=='dev': cf,qf=SIM/ep/'candidates.csv',SIM/ep/'questions.csv'
    else:
        tag={'pub2':'public','priv2':'private'}[ep]; cf,qf=OFF/f'player_identification_candidates2_{tag}.csv',OFF/f'player_identification_test2_{tag}.csv'
    cand=list(csv.DictReader(open(cf,encoding='utf-8-sig',newline=''))); ques=list(csv.DictReader(open(qf,encoding='utf-8-sig',newline='')))
    hs={m:dict(np.load((L/'lane3/emb' if m in('A','C','C2','C3') else R/'r2_h200_20261124/c45_dl/x/emb')/f'{m}_{kind}'/f'hsl_{ep}.npz')) for m in MODELS}
    h=hs['C']; pids=list(h['pids']); pos={p:i for i,p in enumerate(pids)}
    cand=[cand[i] for i in sorted(range(len(cand)),key=lambda i:pos[cand[i]['player_id']])]
    oc,oq=h['candidate_owner'],h['query_owner']; n,nq=len(pids),len(h['qids'])
    assert (oc==np.array([pos[r['player_id']] for r in cand])).all()
    Mc=np.array([meta(r['sgf_content'],r['color']) for r in cand])
    qg=[(r[f'sgf_{j}'],r[f'color_{j}']) for r in ques for j in range(1,int(r['num_games'])+1)]
    assert [r['question_id'] for r in ques]==list(h['qids']) and len(qg)==len(oq)
    Mq=np.array([meta(s,c) for s,c in qg])
    vc=np.all([hs[m]['candidate_valid'] for m in hs],0); vq=np.all([hs[m]['query_valid'] for m in hs],0); has=np.bincount(oq[vq],minlength=nq)>0
    Xc=np.concatenate([l2(hs[m]['candidate_residual'].astype(np.float64)) for m in MODELS],1)
    Xq=np.concatenate([l2(hs[m]['query_residual'].astype(np.float64)) for m in MODELS],1)
    res={'qids':h['qids'],'pids':h['pids']}; t=time.time()
    for w in (0.5,1.0):
        Fc=np.concatenate([Xc,w*Mc],1)/np.sqrt(6+w*w); Fq=np.concatenate([Xq,w*Mq],1)/np.sqrt(6+w*w)
        m=LogisticRegression(C=20.,max_iter=1000).fit(Fc[vc],oc[vc]); lp=m.predict_log_proba(Fq)
        f=np.full((len(Fq),n),lp.min()); f[:,m.classes_]=lp; S=means(f,oq,vq,nq); S[~has]=0; res[f'meta{w}']=S.astype(np.float32)
    np.savez(f'{OUT}/meta_{ep}.npz',**res); print(ep,'meta done',round(time.time()-t),flush=True)
