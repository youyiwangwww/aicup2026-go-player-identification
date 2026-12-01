"""Build official candidate: M1 template (afa91ec4) with V2 rows from adj(z(E2 S) + lam*z(LR))."""
import sys, json, hashlib, numpy as np
from pathlib import Path
ROOT=Path('C:/Users/<local-user>/比賽/ai cup/aicup-go-2026')
L=ROOT/'exp/t1/r1_methods_20261124'
sys.path[:0]=[str(L/'lane1'), str(ROOT)]
from study import standardize, E2, OFF
from round2 import transform, top5
from src.t1_player_id.r1_research import contracts, official_predict, pool_assign
key, lam, name = sys.argv[1], float(sys.argv[2]), sys.argv[3]
base_name = sys.argv[4] if len(sys.argv)>4 else 'E2'
M1=ROOT/'submission/20261124_R1_E2_invsoftmax/submission_player.csv'
assert contracts.sha256(M1).startswith('afa91ec4')
def adj(s): return transform(standardize(s),.25,.5)
rep={}; info={}
for u in ('pub2','priv2'):
    data=pool_assign.load(E2/f'scores_{u}.npz', official=True)
    s=dict(np.load(L/f'lane16/scores/cat6_{u}.npz'))
    a=[{v:i for i,v in enumerate(s['qids'])}[q] for q in data['qids']]
    b=[{v:i for i,v in enumerate(s['pids'])}[p] for p in data['pids']]
    lr=s[key][np.ix_(a,b)].astype(float)
    m1=adj(data['S']); new=adj(standardize(data['S'])+lam*standardize(lr))
    info[u]=dict(top1_changed_vs_M1=int((m1.argmax(1)!=new.argmax(1)).sum()),
                 distinct_top1_M1=int(len(set(m1.argmax(1)))), distinct_top1_new=int(len(set(new.argmax(1)))),
                 lr_alone_top1_agree_M1=int((lr.argmax(1)==m1.argmax(1)).sum()))
    rep.update(zip(data['qids'].tolist(), top5(new, data['pids'])))
assert len(rep)==800
lines=M1.read_bytes().splitlines(keepends=True); out=[lines[0]]; n=0
for line in lines[1:]:
    q=line.decode('utf8').split(',',1)[0]
    if q in rep:
        end=line[len(line.rstrip(b'\r\n')):]; line=','.join([q,*rep[q]]).encode('utf8')+end; n+=1
    out.append(line)
assert n==800 and len(out)==1601
path=L/'lane16/candidates'/name/'submission_player.csv'; path.parent.mkdir(parents=True,exist_ok=True)
with path.open('xb') as f: f.writelines(out)
contracts.validate_submission(path, official_predict.official_universe(OFF))
assert path.read_bytes().splitlines(keepends=True)==out
v1_same=sum(1 for a_,b_ in zip(lines[1:],out[1:]) if a_.decode().split(',',1)[0] not in rep and a_==b_)
info.update(path=str(path), sha256=contracts.sha256(path), v1_rows_identical_to_M1=v1_same, key=key, lam=lam)
json.dump(info, open(path.parent/'build_report.json','w'), indent=1)
print(json.dumps(info, indent=1))
