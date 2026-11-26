"""Parameter-ordered, resumable NQS accuracy scan with shared spin features."""
import argparse
from multiprocessing import get_context
import numpy as np
import torch
from nqs_preview import HERE, run

OUT = HERE/"results/nqs_precision_scan"
CACHE = HERE/"data/cache/nqs_precision_scan"

def count(L,k,h):
    return h*(4*k+h+L+3)+1

def candidates(L, target, kernels=None):
    # Compare a full-span filter and a shorter filter within one storage budget.
    configs=[]
    for k in (kernels if kernels is not None else ((L-1)//2, L-1)):
        h=1
        while count(L,k,h+1)<=target:
            h+=1
        configs.append((count(L,k,h),k,h))
    return sorted(configs)

def fit(job, high_rate_updates=None, exponential=None, lr_start=0.01, lr_end=0.0001):
    if exponential is None:
        exponential = high_rate_updates is None
    high_rate_updates = high_rate_updates or 0
    L,k,h,seed,limit,device=job
    stem=f"L{L}_k{k}_h{h}_s{seed}"
    out,cache=OUT,CACHE
    if exponential:
        assert not high_rate_updates
        folder_name = f"l{L}_exponential"
        if (lr_start, lr_end) != (0.01, 0.0001):
            folder_name += f"_{lr_start:g}_to_{lr_end:g}"
        out = HERE/"results"/folder_name
        cache = HERE/"data/cache"/folder_name
        for folder in (out,cache):
            folder.mkdir(exist_ok=True, parents=True)
    elif high_rate_updates:
        out=HERE/f"results/nqs_lr_switch_{high_rate_updates}"
        cache=HERE/f"data/cache/nqs_lr_switch_{high_rate_updates}"
        for folder in (out,cache):
            folder.mkdir(exist_ok=True, parents=True)
    result=out/f"{stem}.npz"
    checkpoint=cache/f"{stem}.pt"
    def train(model, forward, opt, y, target, ham, energy):
        assert sum(p.numel() for p in model.parameters())==count(L,k,h)
        history=[]
        if result.exists():
            with np.load(result) as d:
                history=list(d["history"])
            if len(history)>=limit or min(history[-1][1:])<1e-8:
                return
            state=torch.load(checkpoint,map_location=device)
            assert state["epoch"]==len(history)
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
        if exponential:
            if not history:
                opt.param_groups[0]["lr"] = lr_start
            scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=(lr_end/lr_start)**(1/99999))
            if history:
                scheduler.load_state_dict(state["scheduler"])
        pred=forward()
        for epoch in range(len(history)+1,limit+1):
            if high_rate_updates and epoch in (1,high_rate_updates+1):
                for group in opt.param_groups:
                    group["lr"] = 0.01 if epoch == 1 else 0.001
            opt.zero_grad()
            (pred-y).square().sum().backward()
            opt.step()
            if exponential:
                scheduler.step()
            pred=forward()
            v=pred.detach().flatten().cpu().numpy().astype(float)
            loss=np.sum((v-target)**2)
            norm=np.linalg.norm(v)
            if not np.isfinite(norm):
                raise FloatingPointError(f"{stem}: nonfinite prediction at update {epoch}")
            if norm == 0:
                # The unnormalized training loss is defined, but the state metrics are undefined.
                history.append((loss, np.inf, np.inf))
                continue
            v/=norm
            f=.5*np.sum((v-np.copysign(1,v@target)*target)**2)
            e=abs(v@(ham@v)-energy)/abs(energy)
            if min(f,e)<1e-8:
                codes=np.load(HERE/f"data/cache/ed_L{L}.npz")["codes"]
                labels=torch.tensor((codes[:,None]>>(2*np.arange(L)))&3,device=device)
                with torch.no_grad():
                    ref=torch.cat([model(torch.nn.functional.one_hot(b,4).float()) for b in labels.split(4096)]).cpu().numpy().astype(float)
                ref/=np.linalg.norm(ref)
                f=.5*np.sum((ref-np.copysign(1,ref@target)*target)**2)
                e=abs(ref@(ham@ref)-energy)/abs(energy)
            history.append((loss,f,e))
            if min(f,e)<1e-8:
                break
        state = dict(epoch=len(history), model=model.state_dict(), optimizer=opt.state_dict())
        if exponential:
            state["scheduler"] = scheduler.state_dict()
        torch.save(state, checkpoint)
        tmp=result.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,config=(L,k,h,seed),parameters=count(L,k,h),high_rate_updates=high_rate_updates,history=history,
                            **({"lr_start":lr_start,"lr_end":lr_end,"schedule_updates":100000} if exponential else {}))
        tmp.replace(result)
    run((L,k,h,seed,device),train)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sizes",type=int,nargs="+",required=True)
    p.add_argument("--budgets",type=int,nargs="+",default=[1024])
    p.add_argument("--limit",type=int,default=100000)
    p.add_argument("--kernels",type=int,nargs="+")
    p.add_argument("--workers",type=int,default=20)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=p.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    jobs=[]
    for L in args.sizes:
        for _,k,h in sorted({config for b in args.budgets for config in candidates(L,b,args.kernels)}):
            jobs.extend((L,k,h,s,args.limit,args.device) for s in range(1234,1244))
    if args.device=="cpu":
        with get_context("fork").Pool(args.workers) as pool:
            pool.map(fit,jobs,chunksize=1)
    else:
        for job in jobs:
            fit(job)
