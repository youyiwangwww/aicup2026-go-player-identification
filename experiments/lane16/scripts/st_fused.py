"""Self-training with fused confidence: F = method1(z(E)+z(lr20)); top FRAC questions by margin -> add their games with
pseudo label to the gallery, refit LR (C=20). Uses no answers."""
import numpy as np, sys, time
from pathlib import Path
from sklearn.linear_model import LogisticRegression
ROOT=Path('C:/Users/<local-user>/比賽/ai cup/aicup-go-2026'); L=ROOT/'exp/t1/r1_methods_20261124'; R=ROOT/'exp/t1'
sys.path[:0]=[str(L/'lane1'),str(ROOT)]
from study import standardize as Z, RELEASE, E2
from round2 import transform
from src.t1_player_id.r1_research import pool_assign
OUT=sys.argv[1]; FRACS=[float(x) for x in sys.argv[2].split(',')]; MODELS=('A','C','C2','C3','C4','C5')
def l2(x): return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def means(X,own,valid,n):
    s=np.zeros((n,X.shape[1])); np.add.at(s,own[valid],X[valid]); c=np.bincount(own[valid],minlength=n); return s/np.maximum(c[:,None],1)
for ep in sys.argv[3:]:
    kind='dev' if ep.startswith('v2_e') else 'off'
    hs={m:dict(np.load((L/'lane3/emb' if m in('A','C','C2','C3') else R/'r2_h200_20261124/c45_dl/x/emb')/f'{m}_{kind}'/f'hsl_{ep}.npz')) for m in MODELS}
    h=hs['C']; oc,oq=h['candidate_owner'],h['query_owner']; n,nq=len(h['pids']),len(h['qids'])
    vc=np.all([hs[m]['candidate_valid'] for m in hs],0); vq=np.all([hs[m]['query_valid'] for m in hs],0); has=np.bincount(oq[vq],minlength=nq)>0
    if kind=='dev': src=dict(np.load(RELEASE/'eval/E2r_pred'/f'pred_{ep}.npz')); Es=src['scores']
    else: src=pool_assign.load(E2/f'scores_{ep}.npz',official=True); Es=src['S']
    a=[{v:i for i,v in enumerate(src['qids'])}[q] for q in h['qids']]; b=[{v:i for i,v in enumerate(src['pids'])}[p] for p in h['pids']]
    E=Es[np.ix_(a,b)].astype(float)  # in HSL order
    lr0=dict(np.load(Path(OUT)/f'cat6_{ep}.npz'))
    assert (lr0['qids']==h['qids']).all() and (lr0['pids']==h['pids']).all()
    F=transform(Z(Z(E)+Z(lr0['lr20'].astype(float))),.25,.5)
    srt=np.sort(F,1); margin=srt[:,-1]-srt[:,-2]; top=F.argmax(1); margin[~has]=-np.inf
    Xc=np.concatenate([l2(hs[m]['candidate_residual'].astype(np.float64)) for m in MODELS],1)/np.sqrt(6)
    Xq=np.concatenate([l2(hs[m]['query_residual'].astype(np.float64)) for m in MODELS],1)/np.sqrt(6)
    res={'qids':h['qids'],'pids':h['pids']}; t=time.time()
    for frac in FRACS:
        chosen=np.argsort(-margin)[:int(frac*nq)]; sel=np.isin(oq,chosen)&vq
        m=LogisticRegression(C=20.,max_iter=1000).fit(np.concatenate([Xc[vc],Xq[sel]]),np.concatenate([oc[vc],top[oq[sel]]]))
        lp=m.predict_log_proba(Xq); f=np.full((len(Xq),n),lp.min()); f[:,m.classes_]=lp; S=means(f,oq,vq,nq); S[~has]=0
        res[f'stf{frac}']=S.astype(np.float32)
    np.savez(f'{OUT}/stf_{ep}.npz',**res); print(ep,'stf done',round(time.time()-t),flush=True)
