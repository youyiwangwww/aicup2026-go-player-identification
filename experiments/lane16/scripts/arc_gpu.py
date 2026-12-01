"""Per-pool MLP+ArcFace head on cat6 per-game embeddings (GPU). Saves arc scores per pool."""
import numpy as np, sys, time, os
import torch, torch.nn as nn, torch.nn.functional as F
R=os.environ['R1EXP']  # .../exp/t1/
OUT=sys.argv[1]; SEEDS=[int(s) for s in sys.argv[2].split(',')]; MODELS=('A','C','C2','C3','C4','C5')
dev=torch.device('cuda')
def l2(x): return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def means(X,own,valid,n):
    s=np.zeros((n,X.shape[1])); np.add.at(s,own[valid],X[valid]); c=np.bincount(own[valid],minlength=n)
    return s/np.maximum(c[:,None],1)
def blocknorm(X): return np.concatenate([l2(X[:,i*256:(i+1)*256]) for i in range(6)],1)/np.sqrt(6)
def load(m,ep,kind):
    base = R+('r1_methods_20261124/lane3/emb/' if m in('A','C','C2','C3') else 'r2_h200_20261124/c45_dl/x/emb/')
    return dict(np.load(base+f'{m}_{kind}/hsl_{ep}.npz'))
for ep in sys.argv[3:]:
    kind='dev' if ep.startswith('v2_e') else 'off'
    hs={m:load(m,ep,kind) for m in MODELS}; h=hs['C']
    oc,oq=h['candidate_owner'],h['query_owner']
    vc=np.all([hs[m]['candidate_valid'] for m in hs],0); vq=np.all([hs[m]['query_valid'] for m in hs],0)
    n=len(h['pids']); nq=len(h['qids']); has=np.bincount(oq[vq],minlength=nq)>0
    Xc=np.concatenate([l2(hs[m]['candidate_residual'].astype(np.float64)) for m in MODELS],1)/np.sqrt(6)
    Xq=np.concatenate([l2(hs[m]['query_residual'].astype(np.float64)) for m in MODELS],1)/np.sqrt(6)
    games=[np.flatnonzero(vc&(oc==i)) for i in range(n)]
    acc_p=0; acc_w=0; t=time.time()
    for seed in SEEDS:
        rng=np.random.default_rng(seed); torch.manual_seed(seed)
        xs,ys=[],[]
        for i,g in enumerate(games):
            for s in (2,3,5):
                if len(g)<s: continue
                for _ in range(8): xs.append(Xc[rng.choice(g,s,replace=False)].mean(0)); ys.append(i)
        Xa=blocknorm(np.array(xs)); ya=np.array(ys)
        Xt=torch.tensor(np.concatenate([Xc[vc],Xa]),dtype=torch.float32,device=dev); yt=torch.tensor(np.concatenate([oc[vc],ya]),device=dev)
        net=nn.Sequential(nn.Linear(1536,1024),nn.BatchNorm1d(1024),nn.ReLU(),nn.Dropout(0.3),nn.Linear(1024,256)).to(dev)
        W=nn.Parameter(torch.randn(n,256,device=dev)*0.01); opt=torch.optim.AdamW(list(net.parameters())+[W],lr=1e-3,weight_decay=1e-3)
        s_,m_=30.,0.2; E=40; sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,E)
        for e in range(E):
            net.train(); perm=torch.randperm(len(Xt),device=dev)
            for b in range(0,len(Xt),256):
                idx=perm[b:b+256]; z=F.normalize(net(Xt[idx]),dim=1); cosv=z@F.normalize(W,dim=1).T
                onehot=F.one_hot(yt[idx],n).bool(); theta=torch.acos(cosv.clamp(-1+1e-6,1-1e-6))
                logits=s_*torch.where(onehot,torch.cos(theta+m_),cosv); loss=F.cross_entropy(logits,yt[idx])
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            Zc=F.normalize(net(torch.tensor(Xc,dtype=torch.float32,device=dev)),dim=1).cpu().numpy().astype(np.float64)
            Zq=F.normalize(net(torch.tensor(Xq,dtype=torch.float32,device=dev)),dim=1).cpu().numpy().astype(np.float64)
            Wn=F.normalize(W,dim=1).detach().cpu().numpy().astype(np.float64)
        P=l2(means(Zc,oc,vc,n)); Q=l2(means(Zq,oq,vq,nq)); Sp=Q@P.T; Sw=Q@Wn.T
        zf=lambda s:(s-s.mean(1,keepdims=True))/np.maximum(s.std(1,keepdims=True),1e-12)
        acc_p=acc_p+zf(Sp); acc_w=acc_w+zf(Sw)
    acc_p[~has]=0; acc_w[~has]=0
    np.savez(f'{OUT}/arcg_{ep}.npz',qids=h['qids'],pids=h['pids'],arc_proto=(acc_p/len(SEEDS)).astype(np.float32),arc_W=(acc_w/len(SEEDS)).astype(np.float32))
    print(ep,'arcg done',round(time.time()-t),'s loss',round(float(loss.detach()),3),flush=True)
