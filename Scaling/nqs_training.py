"""Train one scaling-study NQS on the full ED sector."""

from pathlib import Path
import sys

import numpy as np
from scipy.sparse import load_npz
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from NeuralNetworks import LdepConvPlusFC

def with_training_state(job, train):
    L,k,h,seed,device = job
    with np.load(HERE / f"data/cache/ed_L{L}.npz") as data:
        codes, target, energy = data["codes"], data["target"], data["levels"][0]
    digits = (codes[:,None] >> (2*np.arange(L))) & 3
    spins = digits[digits!=0].reshape(L,-1,L-1)
    assert np.all(spins==spins[:1]) and np.all((digits==0).argmax(1).reshape(L,-1)==np.arange(L)[:,None])
    x = torch.nn.functional.one_hot(torch.tensor(spins[0],device=device),4).float().transpose(1,2).contiguous()
    y = torch.tensor(target,device=device,dtype=torch.float32).reshape(L,-1)
    torch.manual_seed(seed)
    model=LdepConvPlusFC(L,Conv_dim=h,kernel_size=k,ifFC=False).to(device)
    def forward(reference=False):
        if reference:
            labels = torch.tensor(digits, device=device)
            grouped[0] = False
            try:
                return torch.cat([
                    model(torch.nn.functional.one_hot(batch, 4).float())
                    for batch in labels.split(4096)
                ])
            finally:
                grouped[0] = True
        spin=model.pool(torch.tanh(model.conv(x).pow(5)))
        shared=torch.nn.functional.linear(spin,model.fc_2.weight[:,:h],model.fc_2.bias)
        hidden=shared[None,:,:]+model.fc_2.weight[:,h:].T[:,None,:]
        return model.finallayer(torch.tanh(hidden.pow(3))).squeeze(-1)
    if h == 1:
        model.pool.register_forward_hook(lambda module, args, output: output.unsqueeze(-1) if not grouped[0] else output)
    grouped = [True]
    # Verify the grouped contraction against the repository model on all hole positions.
    sample=np.linspace(0,len(codes)-1,100,dtype=int)
    raw=torch.nn.functional.one_hot(torch.tensor(digits[sample],device=device),4).float()
    with torch.no_grad():
        actual = forward().flatten()[sample]
        grouped[0] = False
        reference = model(raw)
        grouped[0] = True
        torch.testing.assert_close(actual, reference, atol=2e-6,rtol=2e-5)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    ham=load_npz(HERE/f"data/cache/hamiltonian_L{L}.npz")
    return train(model, forward, opt, y, target, ham, energy)


def count(L,k,h):
    return h*(4*k+h+L+3)+1

def exponential_folder(length, objective):
    folder = f"l{length}_exponential"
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

def fit(job, *, stop_below=1e-8, stop_requested=None, objective="amplitude_sse"):
    if objective not in ("amplitude_sse", "infidelity"):
        raise ValueError(f"Unknown training objective: {objective}")
    use_infidelity = objective == "infidelity"
    lr_start, lr_end = 0.01, 0.0001
    L,k,h,seed,limit,device=job
    score_on_gpu = use_infidelity and L == 19 and device == "cuda"
    verification_threshold = stop_below + 1e-12 if score_on_gpu and stop_below > 0 else stop_below
    stem=f"L{L}_k{k}_h{h}_s{seed}"
    folder_name = exponential_folder(L, objective)
    out = HERE / "results" / folder_name
    cache = HERE / "data/cache" / folder_name
    for folder in (out, cache):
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
        if not history:
            opt.param_groups[0]["lr"] = lr_start
        scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=(lr_end / lr_start) ** (1 / 99999))
        if history:
            scheduler.load_state_dict(state["scheduler"])
        start = len(history)
        pred=forward()
        for epoch in range(len(history)+1,limit+1):
            if stop_requested is not None and (epoch == start + 1 or epoch % 64 == 0):
                if stop_requested():
                    break
            opt.zero_grad()
            if use_infidelity:
                unit_prediction = torch.nn.functional.normalize(pred.flatten(), dim=0)
                residual = unit_prediction - (unit_prediction @ unit_target) * unit_target
                residual.square().sum().backward()
            else:
                (pred-y).square().sum().backward()
            opt.step()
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
        state = dict(epoch=len(history), model=model.state_dict(), optimizer=opt.state_dict(),
                     scheduler=scheduler.state_dict())
        checkpoint_tmp = checkpoint.with_suffix(".tmp")
        torch.save(state, checkpoint_tmp)
        checkpoint_tmp.replace(checkpoint)
        tmp=result.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, config=(L, k, h, seed), parameters=count(L, k, h),
                            high_rate_updates=0, history=history, objective=objective,
                            lr_start=lr_start, lr_end=lr_end, schedule_updates=100000)
        tmp.replace(result)
        return len(history), last_error
    return with_training_state((L, k, h, seed, device), train)
