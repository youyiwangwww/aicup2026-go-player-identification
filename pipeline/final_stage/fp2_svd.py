# 原始檔：exp/t1/r1_methods_20261124/lane16/scripts/fp2_svd.py。只改路徑參數。
"""fp2 tokens per game -> pool TF-IDF -> SVD 256, rows aligned to HSL npz order."""
import argparse
import sys, time, hashlib, numpy as np
from pathlib import Path
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--emb-dir', required=True, type=Path, help='Directory containing A_off, C_off, etc.')
parser.add_argument('--tests-dir', type=Path, help='Official test CSV directory')
parser.add_argument('--sim-dir', type=Path, help='Simulated development episode directory')
parser.add_argument('--out', required=True, type=Path, help='Output directory')
parser.add_argument('pools', nargs='+', help='Pool names (e.g. pub2 priv2)')
args = parser.parse_args()
OUT = args.out
if any(pool.startswith('v2_e') for pool in args.pools) and args.sim_dir is None:
    parser.error('--sim-dir is required for simulated development episodes')
if any(not pool.startswith('v2_e') for pool in args.pools) and args.tests_dir is None:
    parser.error('--tests-dir is required for official pools')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.t1_player_id.r1_research.opp_probe import tokens, read_csv, color
OUT.mkdir(parents=True, exist_ok=True)
SIM, OFF, EMB = args.sim_dir, args.tests_dir, args.emb_dir
DIM=1<<18
def h(t): return int.from_bytes(hashlib.blake2b(t.encode(),digest_size=8).digest(),'little')%DIM
def rows(games):
    ind,ptr=[],[0]
    for sgf,c in games:
        ind.extend(sorted({h(t) for t in tokens(sgf,c)})); ptr.append(len(ind))
    return sparse.csr_matrix((np.ones(len(ind)),ind,ptr),shape=(len(games),DIM))
for ep in args.pools:
    t=time.time()
    if ep.startswith('v2_e'): cf,qf,kind=SIM/ep/'candidates.csv',SIM/ep/'questions.csv','dev'
    else:
        tag={'pub2':'public','priv2':'private'}[ep]
        cf,qf,kind=OFF/f'player_identification_candidates2_{tag}.csv',OFF/f'player_identification_test2_{tag}.csv','off'
    cand=read_csv(cf); ques=read_csv(qf)
    pids=sorted({r['player_id'] for r in cand}); pos={p:i for i,p in enumerate(pids)}
    order=sorted(range(len(cand)),key=lambda i:pos[cand[i]['player_id']])  # stable: keeps CSV order within player
    cand=[cand[i] for i in order]
    oc=np.array([pos[r['player_id']] for r in cand]); cg=[(r['sgf_content'],color(r['color'])) for r in cand]
    qids=[r['question_id'] for r in ques]; qg=[]; oq=[]
    for i,r in enumerate(ques):
        for j in range(1,int(r['num_games'])+1): qg.append((r[f'sgf_{j}'],color(r[f'color_{j}']))); oq.append(i)
    oq=np.array(oq)
    ref=np.load(EMB/f'C_{kind}/hsl_{ep}.npz')
    assert list(ref['pids'])==pids and list(ref['qids'])==qids, 'id order'
    assert (ref['candidate_owner']==oc).all() and (ref['query_owner']==oq).all(), 'owner order'
    t1=time.time(); Xc=rows(cg); Xq=rows(qg); t2=time.time()
    X=sparse.vstack([Xc,Xq]).tocsr()
    df=np.asarray(X.sum(0)).ravel(); keep=np.flatnonzero(df>=2); X=X[:,keep]; df=df[keep]
    idf=np.log((1+X.shape[0])/(1+df))+1; X=(X@sparse.diags(idf)).tocsr()
    nr=np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()); X=sparse.diags(1/np.maximum(nr,1e-12))@X
    V=TruncatedSVD(256,random_state=0).fit_transform(X)
    np.savez(f'{OUT}/fp2svd_{ep}.npz',candidate=V[:len(cg)].astype(np.float32),query=V[len(cg):].astype(np.float32),
             qids=np.array(qids),pids=np.array(pids),kept=len(keep))
    print(ep,'fp2svd done tok',round(t2-t1),'s total',round(time.time()-t),'s kept',len(keep),flush=True)
