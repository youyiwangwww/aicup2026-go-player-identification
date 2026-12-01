"""lane14 round2 whole-game pattern tokens per game -> pool TF-IDF -> SVD 256, rows aligned to HSL order."""
import sys, time, csv, hashlib, numpy as np, os
from pathlib import Path
from multiprocessing import Pool
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
ROOT=Path('C:/Users/<local-user>/比賽/ai cup/aicup-go-2026'); L14=ROOT/'exp/t1/r1_methods_20261124/lane14'
sys.path[:0]=[str(L14),str(ROOT)]
csv.field_size_limit(10**9)
SIM=ROOT/'.r1-worktree/exp/t1/r1_research/sims'; OFF=ROOT/'exp/t1/official_input_v2_20261108/tests'; EMB=ROOT/'exp/t1/r1_methods_20261124/lane3/emb'
DIM=1<<18
def work(args):
    import round2_pattern_fp as rp
    sgf,color=args
    out=rp.game_tokens(sgf,color)
    bag=out[0] if isinstance(out,tuple) else out
    idx={}
    flat=[]
    for t,c in bag.items():
        if isinstance(c,dict):
            flat.extend(((t,u),v) for u,v in c.items())
        else:
            flat.append((t,c))
    for t,c in flat:
        k=int.from_bytes(hashlib.blake2b(repr(t).encode(),digest_size=8).digest(),'little')%DIM; idx[k]=idx.get(k,0)+float(c)
    return idx
if __name__=='__main__':
    OUT=sys.argv[1]
    with Pool(6) as pool:
        for ep in sys.argv[2:]:
            t=time.time()
            if ep.startswith('v2_e'): cf,qf,kind=SIM/ep/'candidates.csv',SIM/ep/'questions.csv','dev'
            else:
                tag={'pub2':'public','priv2':'private'}[ep]; cf,qf,kind=OFF/f'player_identification_candidates2_{tag}.csv',OFF/f'player_identification_test2_{tag}.csv','off'
            cand=list(csv.DictReader(open(cf,encoding='utf-8-sig',newline=''))); ques=list(csv.DictReader(open(qf,encoding='utf-8-sig',newline='')))
            ref=np.load(EMB/f'C_{kind}/hsl_{ep}.npz'); pids=list(ref['pids']); pos={p:i for i,p in enumerate(pids)}
            cand=[cand[i] for i in sorted(range(len(cand)),key=lambda i:pos[cand[i]['player_id']])]
            assert (ref['candidate_owner']==np.array([pos[r['player_id']] for r in cand])).all()
            qg=[(r[f'sgf_{j}'],r[f'color_{j}']) for r in ques for j in range(1,int(r['num_games'])+1)]
            assert [r['question_id'] for r in ques]==list(ref['qids']) and len(qg)==len(ref['query_owner'])
            games=[(r['sgf_content'],r['color']) for r in cand]+qg
            bags=pool.map(work,games,chunksize=64)
            ind,val,ptr=[],[],[0]
            for b in bags: ind.extend(b.keys()); val.extend(b.values()); ptr.append(len(ind))
            X=sparse.csr_matrix((np.log1p(np.array(val,float)),ind,ptr),shape=(len(games),DIM))
            df=np.asarray((X>0).sum(0)).ravel(); keep=np.flatnonzero(df>=2); X=X[:,keep]; df=df[keep]
            X=(X@sparse.diags(np.log((1+X.shape[0])/(1+df))+1)).tocsr()
            nr=np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()); X=sparse.diags(1/np.maximum(nr,1e-12))@X
            V=TruncatedSVD(256,random_state=0).fit_transform(X)
            np.savez(f'{OUT}/patsvd_{ep}.npz',candidate=V[:len(cand)].astype(np.float32),query=V[len(cand):].astype(np.float32),qids=ref['qids'],pids=ref['pids'],kept=len(keep))
            print(ep,'patsvd done',round(time.time()-t),'s kept',len(keep),flush=True)
