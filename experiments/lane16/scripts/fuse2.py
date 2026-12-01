import sys, json, numpy as np
L='C:/Users/<local-user>/比賽/ai cup/aicup-go-2026/exp/t1/r1_methods_20261124/'
sys.path[:0]=[L+'lane1', 'C:/Users/<local-user>/比賽/ai cup/aicup-go-2026']
from study import ranking, paired_ci, standardize, RELEASE
from round2 import transform
SC=L+'lane16/scores/'
def adj(s,t=.25,w=.5): return transform(standardize(s),t,w)
def reord(src,key_src,target):
    a=[{v:i for i,v in enumerate(src['qids'])}[q] for q in target['qids']]
    b=[{v:i for i,v in enumerate(src['pids'])}[p] for p in target['pids']]
    return src[key_src][np.ix_(a,b)].astype(float)
specs=[s.split(':') for s in sys.argv[1:]]  # name:fileprefix:key
D=[]
for i in range(5):
    ep=f'v2_e{i}'; p=dict(np.load(RELEASE/'eval/E2r_pred'/f'pred_{ep}.npz'))
    d=dict(answers=p['answers'],group=p['group'],N=p['N'],color=p['color'],E2r=p['scores'].astype(float))
    d['lr20']=reord(dict(np.load(SC+f'cat6_{ep}.npz')),'lr20',p)
    for name,pre,key in specs: d[name]=reord(dict(np.load(SC+f'{pre}_{ep}.npz')),key,p)
    D.append(d)
def score(fn): return [ranking(fn(d),d['answers'])[1] for d in D]
def summ(v,base):
    sel=float(np.mean([x.mean() for x in v[:3]])); dl=np.concatenate(v[3:])-np.concatenate(base[3:])
    return dict(sel=round(sel,5),dsel=round(sel-float(np.mean([x.mean() for x in base[:3]])),5),
                diag=round(float(np.concatenate(v[3:]).mean()),5),ddiag=round(float(dl.mean()),5),ci=[round(x,5) for x in paired_ci(dl,D[3:])])
Z=standardize
m1=score(lambda d:adj(d['E2r'])); ref=score(lambda d:adj(Z(d['E2r'])+Z(d['lr20'])))
print('ref lr20 lam1 vs M1',summ(ref,m1))
for name,_,_ in specs:
    for lam in (0.75,1,1.5,2):
        v=score(lambda d,lam=lam:adj(Z(d['E2r'])+lam*Z(d[name])))
        print(name,lam,'vsM1',summ(v,m1),'vsREF',summ(v,ref)['ddiag'],summ(v,ref)['dsel'])
