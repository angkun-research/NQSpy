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

def exponential_folder(length, objective, lr_start=0.01, lr_end=0.0001):
    folder = f"l{length}_exponential"
    if (lr_start, lr_end) != (0.01, 0.0001):
        folder += f"_{lr_start:g}_to_{lr_end:g}"
    if objective == "infidelity":
        folder += "_infidelity"
    return folder

def cpu_state_errors(vector, target, hamiltonian, energy):
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        return norm, np.inf, np.inf
    vector /= norm
    fidelity_error = 0.5 * np.sum((vector - np.copysign(1, vector @ target) * target)**2)
    energy_error = abs(vector @ (hamiltonian @ vector) - energy) / abs(energy)
    return norm, fidelity_error, energy_error

def gpu_state_errors(target, hamiltonian, energy, device):
    target = torch.as_tensor(target, device=device)
    matrix = torch.sparse_csr_tensor(
        hamiltonian.indptr, hamiltonian.indices, hamiltonian.data,
        size=hamiltonian.shape, device=device,
    )

    def measure(prediction):
        vector = prediction.detach().flatten().to(dtype=torch.float64)
        norm = torch.linalg.vector_norm(vector)
        vector = vector / norm.clamp_min(torch.finfo(vector.dtype).tiny)
        overlap = vector @ target
        sign = torch.copysign(torch.ones_like(overlap), overlap)
        fidelity_error = 0.5 * (vector - sign * target).square().sum()
        energy_error = ((vector @ (matrix @ vector)) - energy).abs() / abs(energy)
        return torch.stack((norm, fidelity_error, energy_error)).tolist()

    return measure

def candidates(L, target, kernels=None):
    # Compare a full-span filter and a shorter filter within one storage budget.
    configs=[]
    for k in (kernels if kernels is not None else ((L-1)//2, L-1)):
        h=1
        while count(L,k,h+1)<=target:
            h+=1
        configs.append((count(L,k,h),k,h))
    return sorted(configs)

def fit(job, high_rate_updates=None, exponential=None, lr_start=0.01, lr_end=0.0001,
        *, stop_below=1e-8, stop_requested=None, objective="amplitude_sse"):
    if exponential is None:
        exponential = high_rate_updates is None
    if objective not in ("amplitude_sse", "infidelity"):
        raise ValueError(f"Unknown training objective: {objective}")
    use_infidelity = objective == "infidelity"
    if use_infidelity and not exponential:
        raise ValueError("Direct infidelity requires the exponential schedule")
    high_rate_updates = high_rate_updates or 0
    L,k,h,seed,limit,device=job
    score_on_gpu = use_infidelity and L == 19 and device == "cuda"
    verification_threshold = stop_below + 1e-12 if score_on_gpu and stop_below > 0 else stop_below
    stem=f"L{L}_k{k}_h{h}_s{seed}"
    out,cache=OUT,CACHE
    if exponential:
        assert not high_rate_updates
        folder_name = exponential_folder(L, objective, lr_start, lr_end)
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
        if use_infidelity:
            unit_target = torch.nn.functional.normalize(y.flatten(), dim=0)
        if score_on_gpu:
            measure = gpu_state_errors(target, ham, energy, device)
        history=[]
        saved_updates = 0
        if result.exists():
            with np.load(result) as d:
                history=list(d["history"])
            saved_updates = len(history)
            if len(history)>=limit or min(history[-1][1:])<stop_below:
                return len(history), min(history[-1][1:])
            state = torch.load(checkpoint, map_location=device) if checkpoint.exists() else None
            if state is not None and state["epoch"] == saved_updates:
                model.load_state_dict(state["model"])
                opt.load_state_dict(state["optimizer"])
            elif stop_requested is not None:
                print(f"{stem}: replaying seed after an interrupted checkpoint", flush=True)
                history = []
            else:
                raise RuntimeError(f"{stem}: checkpoint and history do not match")
        if exponential:
            if not history:
                opt.param_groups[0]["lr"] = lr_start
            scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=(lr_end/lr_start)**(1/99999))
            if history:
                scheduler.load_state_dict(state["scheduler"])
        start = len(history)
        pred=forward()
        for epoch in range(len(history)+1,limit+1):
            if stop_requested is not None and (epoch == start + 1 or epoch % 64 == 0):
                if stop_requested():
                    break
            if high_rate_updates and epoch in (1,high_rate_updates+1):
                for group in opt.param_groups:
                    group["lr"] = 0.01 if epoch == 1 else 0.001
            opt.zero_grad()
            if use_infidelity:
                unit_prediction = torch.nn.functional.normalize(pred.flatten(), dim=0)
                residual = unit_prediction - (unit_prediction @ unit_target) * unit_target
                residual.square().sum().backward()
            else:
                (pred-y).square().sum().backward()
            opt.step()
            if exponential:
                scheduler.step()
            pred=forward()
            loss = np.inf
            if score_on_gpu:
                norm, f, e = measure(pred)
                if epoch == start + 1 and norm > 0:
                    vector = pred.detach().flatten().cpu().numpy().astype(float)
                    np.testing.assert_allclose((norm, f, e), cpu_state_errors(vector, target, ham, energy),
                                               rtol=1e-10, atol=1e-12)
            else:
                vector = pred.detach().flatten().cpu().numpy().astype(float)
                if not use_infidelity:
                    loss = np.sum((vector-target)**2)
                norm, f, e = cpu_state_errors(vector, target, ham, energy)
            if not np.isfinite(norm):
                raise FloatingPointError(f"{stem}: nonfinite prediction at update {epoch}")
            if norm == 0:
                # The unnormalized training loss is defined, but the state metrics are undefined.
                history.append((loss, np.inf, np.inf))
                continue
            if min(f,e)<verification_threshold:
                with torch.no_grad():
                    ref=forward(reference=True).cpu().numpy().astype(float)
                _, f, e = cpu_state_errors(ref, target, ham, energy)
            if use_infidelity and np.isfinite(f):
                loss = f * (2 - f)
            history.append((loss,f,e))
            if min(f,e)<stop_below:
                break
        last_error = min(history[-1][1:]) if history else np.inf
        if len(history) == start or (len(history) < saved_updates and last_error >= stop_below):
            return start, last_error
        state = dict(epoch=len(history), model=model.state_dict(), optimizer=opt.state_dict())
        if exponential:
            state["scheduler"] = scheduler.state_dict()
        checkpoint_tmp = checkpoint.with_suffix(".tmp")
        torch.save(state, checkpoint_tmp)
        checkpoint_tmp.replace(checkpoint)
        tmp=result.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,config=(L,k,h,seed),parameters=count(L,k,h),high_rate_updates=high_rate_updates,history=history,
                            objective=objective,
                            **({"lr_start":lr_start,"lr_end":lr_end,"schedule_updates":100000} if exponential else {}))
        tmp.replace(result)
        return len(history), last_error
    return run((L,k,h,seed,device),train)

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
