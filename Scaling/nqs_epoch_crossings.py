"""Record post-update, full-sector errors and stop on joint success at 1e-8."""
import csv
import json
from multiprocessing import get_context
import numpy as np
from nqs_preview import HERE, run

ROOT = HERE / "results"
OUT = ROOT / "nqs_epoch_crossings"
TOLS = 10.**-np.arange(2,9)

def train(job):
    length,k,h,seed = job
    path = OUT / f"L{length}_k{k}_h{h}_seed{seed}.npz"
    if path.exists():
        return
    def track(model, forward, opt, y, target, ham, energy):
        pred = forward()
        history = []
        for epoch in range(1,10001):
            opt.zero_grad()
            (pred-y).square().sum().backward()
            opt.step()
            pred = forward()
            v = pred.detach().flatten().cpu().numpy().astype(float)
            norm = np.linalg.norm(v)
            f = e = float("inf")
            if norm > 0 and np.isfinite(norm):
                v /= norm
                f = .5*np.sum((v-np.copysign(1,v@target)*target)**2)
                e = abs(v@(ham@v)-energy)/abs(energy)
            history.append((f,e))
            if max(f,e)<1e-8:
                break
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,config=job,errors=history,parameters=sum(p.numel() for p in model.parameters()))
        tmp.replace(path)
    run((*job,"cpu"),track)

def jobs():
    configs=set()
    for p in (ROOT/"nqs_first_test/records").glob("*_u10000.json"):
        row=json.loads(p.read_text())
        configs.add(tuple(row[key] for key in ("L","kernel","width","seed")))
    for p in (ROOT/"nqs_screen").glob("*.csv"):
        with p.open() as f:
            row=next(csv.DictReader(f))
        if int(row["L"])<=15 and int(row["parameters"])<=512:
            configs.add(tuple(int(row[key]) for key in ("L","kernel","width","seed")))
    configs.update((L,k,h,seed) for L,k,h in {(L,k,h) for L,k,h,_ in configs if 7 <= L <= 15} for seed in range(1234,1244))
    return sorted(configs, reverse=True)

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with get_context("fork").Pool(40) as pool:
        for _ in pool.imap_unordered(train,jobs()):
            pass
