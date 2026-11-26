"""L=7 width and update-budget experiment with direct full-sector verification."""
import argparse
from multiprocessing import get_context
import numpy as np
import torch
from nqs_preview import HERE, run

def fit(job):
    k,h,seed,limit=job
    out=HERE/"results/l7_precision"
    out.mkdir(exist_ok=True)
    path=out/f"k{k}_h{h}_s{seed}_u{limit}.npz"
    if path.exists():
        return
    def observe(model,forward,opt,y,target,ham,energy):
        hist=[]
        pred=forward()
        for step in range(1,limit+1):
            opt.zero_grad()
            (pred-y).square().sum().backward()
            opt.step()
            pred=forward()
            v=pred.detach().numpy().flatten().astype(float)
            loss=np.sum((v-target)**2)
            norm=np.linalg.norm(v)
            assert norm>0 and np.isfinite(norm)
            v/=norm
            f=.5*np.sum((v-np.copysign(1,v@target)*target)**2)
            e=abs(v@(ham@v)-energy)/abs(energy)
            hist.append((loss,f,e))
            if min(f,e)<1e-8:
                codes=np.load(HERE/"data/cache/ed_L7.npz")["codes"]
                raw=torch.nn.functional.one_hot(torch.tensor((codes[:,None]>>(2*np.arange(7)))&3),4).float()
                with torch.no_grad():
                    ref=model(raw).numpy().astype(float)
                ref/=np.linalg.norm(ref)
                ff=.5*np.sum((ref-np.copysign(1,ref@target)*target)**2)
                ee=abs(ref@(ham@ref)-energy)/abs(energy)
                if min(ff,ee)<1e-8:
                    hist[-1]=(loss,ff,ee)
                    torch.save(model.state_dict(),path.with_suffix(".pt"))
                    break
        np.savez_compressed(path,config=(k,h,seed,limit),history=hist)
    run((7,k,h,seed,"cpu"),observe)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--limit",type=int,default=10000)
    parser.add_argument("--configs",nargs="+",default=["4,8","4,12","6,10","2,15"])
    args=parser.parse_args()
    jobs=[(*map(int,kh.split(",")),seed,args.limit) for kh in args.configs for seed in range(1234,1244)]
    with get_context("fork").Pool(20) as pool:
        pool.map(fit,jobs)
