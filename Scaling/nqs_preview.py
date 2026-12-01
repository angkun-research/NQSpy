"""Full-sector training using shared spin features across all hole positions."""
import argparse
import csv
import time
from multiprocessing import get_context
import numpy as np
import torch
from scipy.sparse import load_npz
from nqs_large_screen import HERE, LdepConvPlusFC

def run(job, epoch_observer=None):
    L,k,h,seed,device = job
    dest = HERE/"results/nqs_screen"/f"L{L}_k{k}_h{h}_seed{seed}.csv"
    if epoch_observer is None and dest.exists():
        return
    data = np.load(HERE/f"data/cache/ed_L{L}.npz")
    codes, target, energy = data["codes"],data["target"],data["levels"][0]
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
    if epoch_observer is not None:
        return epoch_observer(model, forward, opt, y, target, ham, energy)
    start=time.monotonic()
    rows=[]
    for epoch in range(1,10001):
        opt.zero_grad()
        (forward()-y).square().sum().backward()
        opt.step()
        if epoch in (2000,10000):
            with torch.no_grad():
                v=forward().flatten().cpu().numpy().astype(float)
            norm=np.linalg.norm(v)
            f=e=float("inf")
            if norm>0 and np.isfinite(norm):
                v/=norm
                f=.5*np.linalg.norm(v-np.copysign(1,v@target)*target)**2
                e=abs(v@(ham@v)-energy)/abs(energy)
            rows.append([L,k,h,sum(p.numel() for p in model.parameters()),seed,epoch,norm,f,e,time.monotonic()-start])
    tmp=dest.with_suffix(".preview.tmp")
    with tmp.open("w") as stream:
        w=csv.writer(stream)
        w.writerow(["L","kernel","width","parameters","seed","epochs","norm","infidelity","relative_energy_error","seconds"])
        w.writerows(rows)
    tmp.replace(dest)
    print(rows[-1],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("device",choices=["cpu","cuda"])
    device=parser.parse_args().device
    sizes=[(5,2,4),(7,2,6),(9,4,6),(11,4,6),(5,2,8),(7,4,8),(9,4,8),(11,4,8)] if device=="cpu" else [(13,5,8),(15,6,8),(13,5,10),(15,6,9)]
    jobs=[(L,k,h,s,device) for L,k,h in sizes for s in range(1234,1237)]
    if device=="cpu":
        with get_context("fork").Pool(12) as pool:
            pool.map(run,jobs)
    else:
        for job in jobs:
            run(job)
