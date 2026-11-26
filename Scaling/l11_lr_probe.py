"""Paired learning-rate probe for the L=11 best previous 4096-budget model."""
from multiprocessing import get_context
import numpy as np
from nqs_preview import HERE, run

def probe(seed, scheduled=False, three_stage=False, control=False, long_run=False):
    folder = "l11_lr_schedule" if scheduled else "l11_lr_probe"
    if three_stage:
        folder = "l11_lr_three_stage"
    if control:
        folder = "l11_lr_6k4k"
    if long_run:
        folder = "l11_lr_1e-2_100k"
    def train(model,forward,opt,y,target,ham,energy):
        pred=forward()
        for group in opt.param_groups:
            group["lr"]=0.1 if three_stage else 0.01
        history=[]
        for step in range(100000 if long_run else 20000 if scheduled else 10000):
            if scheduled and step == 10000:
                for group in opt.param_groups:
                    group["lr"] = 0.001
            if (three_stage and step in (1000,6000)) or (control and step == 6000):
                for group in opt.param_groups:
                    group["lr"] = 0.01 if step == 1000 else 0.001
            opt.zero_grad()
            (pred-y).square().sum().backward()
            opt.step()
            pred=forward()
            v=pred.detach().flatten().numpy().astype(float)
            loss=np.sum((v-target)**2)
            v/=np.linalg.norm(v)
            history.append((loss,0.5*np.sum((v-np.copysign(1,v@target)*target)**2),abs(v@(ham@v)-energy)/abs(energy)))
            if long_run and (step + 1) % 10000 == 0:
                print(seed, step + 1, flush=True)
                np.savez_compressed(HERE/f"results/{folder}/seed{seed}.npz", history=history)
        np.savez_compressed(HERE/f"results/{folder}/seed{seed}.npz",history=history)
    run((11,10,42,seed,"cpu"),train)

if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheduled", action="store_true")
    parser.add_argument("--three-stage", action="store_true")
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--long-run", action="store_true")
    args = parser.parse_args()
    scheduled = args.scheduled
    if sum((scheduled,args.three_stage,args.control,args.long_run)) > 1:
        parser.error("choose a single schedule")
    (HERE/"results"/("l11_lr_1e-2_100k" if args.long_run else "l11_lr_6k4k" if args.control else "l11_lr_three_stage" if args.three_stage else "l11_lr_schedule" if scheduled else "l11_lr_probe")).mkdir(exist_ok=True)
    with get_context("fork").Pool(10) as pool:
        pool.starmap(probe, [(seed, scheduled, args.three_stage, args.control, args.long_run) for seed in range(1234,1244)])
