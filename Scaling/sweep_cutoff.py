"""Report finite-size scaling versus normalized singular-value cutoff."""
import csv
import numpy as np
from cutoff_scaling import HERE, measure

from ed_target import main as generate_ed
from run_mps import save_mps
from charge_mps import factor_target, sector_amplitudes

sizes = (5,7,9,11,13,17,19,21)
for length in sizes:
    cache = HERE / "data/cache"
    if not (cache / f"ed_L{length}.npz").exists():
        generate_ed(length)
    path = cache / f"target_mps_L{length}.npz"
    if not path.exists():
        with np.load(cache / f"ed_L{length}.npz") as archive:
            codes, vector = archive["codes"], archive["target"]
        tensors, _ = factor_target(codes, vector, length)
        assert np.linalg.norm(sector_amplitudes(tensors, codes) - vector) < 1e-10
        save_mps(path, tensors)

with (HERE / "results/cutoff_sweep.csv").open("w") as data, (HERE / "results/cutoff_fits.csv").open("w") as fits:
    rows, models = csv.writer(data), csv.writer(fits)
    rows.writerow(["singular_cutoff","L","max_bond","parameters","infidelity","relative_energy_error","mean_amplitude_flops"])
    models.writerow(["singular_cutoff","quantity","quadratic_a","quadratic_b","quadratic_c","power_prefactor","power_exponent"])
    for exponent in range(2,9):
        cutoff = 10.0**-exponent
        values = np.array([measure(L,cutoff) for L in sizes])
        for row in values:
            rows.writerow([cutoff,*row])
        for name, y in [("parameters",values[:,2]),("max_bond",values[:,1])]:
            L = values[:,0]
            a,b,c = np.polynomial.polynomial.polyfit(L,y,2)
            slope, intercept = np.polyfit(np.log(L),np.log(y),1)
            models.writerow([cutoff,name,a,b,c,np.exp(intercept),slope])
            if name=="parameters":
                print(cutoff,values[:,1].astype(int),y.astype(int),slope,flush=True)
