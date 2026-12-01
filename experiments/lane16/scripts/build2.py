"""Official candidate: z(E2 S) + sum w_i z(term_i) -> method 1; V1 rows from the galLR file (871db84d).
Usage: build2.py <name> file:key:weight ..."""
import sys, json, numpy as np
from pathlib import Path
ROOT=Path('C:/Users/<local-user>/比賽/ai cup/aicup-go-2026'); L=ROOT/'exp/t1/r1_methods_20261124'
sys.path[:0]=[str(L/'lane1'), str(ROOT)]
from study import standardize as Z, E2, OFF
from round2 import transform, top5
from src.t1_player_id.r1_research import contracts, official_predict, pool_assign
name=sys.argv[1]; terms=[(a,b,float(c)) for a,b,c in (t.split(':') for t in sys.argv[2:])]
TPL=ROOT/'submission/20261124_R1_E2_invsoftmax_galLR/submission_player.csv'; REF=TPL
assert contracts.sha256(TPL).startswith('871db84d')
ref_rows={l.split(',',1)[0]:l for l in TPL.read_text(encoding='utf-8').splitlines()[1:]}
rep={}; info={'terms':sys.argv[2:]}
for u in ('pub2','priv2'):
    data=pool_assign.load(E2/f'scores_{u}.npz', official=True); S=Z(data['S'])
    for f,k,w in terms:
        s=dict(np.load(L/f'lane16/scores/{f}_{u}.npz'))
        a=[{v:i for i,v in enumerate(s['qids'])}[q] for q in data['qids']]; b=[{v:i for i,v in enumerate(s['pids'])}[p] for p in data['pids']]
        S=S+w*Z(s[k][np.ix_(a,b)].astype(float))
    new=transform(Z(S),.25,.5); t5=top5(new,data['pids'])
    rep.update(zip(data['qids'].tolist(), t5))
    info[u]=dict(top1_changed_vs_galLR=int(sum(ref_rows[q].split(',')[1]!=r[0] for q,r in zip(data['qids'].tolist(),t5))),
                 distinct_top1=int(len(set(new.argmax(1)))))
lines=TPL.read_bytes().splitlines(keepends=True); out=[lines[0]]; n=0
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
info.update(path=str(path), sha256=contracts.sha256(path),
            v1_rows_identical_to_galLR=sum(1 for a_,b_ in zip(lines[1:],out[1:]) if a_.decode().split(',',1)[0] not in rep and a_==b_))
json.dump(info, open(path.parent/'build_report.json','w'), indent=1); print(json.dumps(info, indent=1))
