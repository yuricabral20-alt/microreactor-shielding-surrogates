import csv, glob, math, os, re, sys
import h5py, numpy as np
B = sys.argv[1]; conf = B + "/03_OpenMC/trabalho/rev00/confirmacao"; camp = B + "/03_OpenMC/trabalho/rev00/campanha"
def doses(sp):
    out = {}
    with h5py.File(sp, "r") as f:
        for k in f["tallies"]:
            if not k.startswith("tally "): continue
            t = f["tallies"][k]; nome = t["name"][()].decode()
            if nome.startswith("dose_det_"):
                n = t["n_realizations"][()]
                s = t["results"][:, 0, 0].sum(); s2 = t["results"][:, 0, 1].sum()
                m = s / n; var = (s2 / n - m * m) / (n - 1) if n > 1 else float("nan")
                out[nome] = (m, math.sqrt(max(var, 0)))
    return out
print("E8b. Evolução da dose efetiva acumulada nas confirmações (razão ao valor final, n + gama, por detector)")
for i in ("1001", "1002", "1003", "1004"):
    sps = sorted(glob.glob(f"{conf}/run_{i}/producao/statepoint.*.h5"), key=lambda p: int(re.findall(r"statepoint\.(\d+)\.h5", p)[0]))
    serie = []
    for sp in sps:
        lot = int(re.findall(r"statepoint\.(\d+)\.h5", sp)[0])
        d = doses(sp)
        r = d["dose_det_r_n"][0] + d["dose_det_r_g"][0]; e = d["dose_det_e_n"][0] + d["dose_det_e_g"][0]
        rr = math.hypot(d["dose_det_r_n"][1], d["dose_det_r_g"][1]) / r if r > 0 else float("nan")
        re_ = math.hypot(d["dose_det_e_n"][1], d["dose_det_e_g"][1]) / e if e > 0 else float("nan")
        serie.append((lot, r, e, rr, re_))
    rf, ef = serie[-1][1], serie[-1][2]
    print(f"  {i}: lotes | radial/final (RSD) | axial/final (RSD)")
    for lot, r, e, rr, re_ in serie:
        print(f"     {lot:6d} | {r/rf:7.3f} ({rr:5.0%}) | {e/ef:7.3f} ({re_:5.0%})")
# E8a: campanha x refinado (só os refinados mudam)
c0 = {r["id"]: r for r in csv.DictReader(open(camp + "/hstar10_campanha_2026-11-14.csv"))}
c1 = {r["id"]: r for r in csv.DictReader(open(camp + "/hstar10_refinado_poster_2026-11-15.csv"))}
doe = {r["id"]: r for r in csv.DictReader(open(B + "/05_Codigo_Rev00/doe/doe_rev00.csv"))}
print("\nE8a. Configurações com rótulo alterado pelo refinamento: Δ = log10 H*(refinado) − log10 H*(campanha)")
for k, nome in (("r", "radial"), ("e", "axial")):
    ds = []
    for i in c1:
        a, b = c0.get(i, {}).get(f"det_{k}_log10_Hstar"), c1[i].get(f"det_{k}_log10_Hstar")
        if a in (None, "", "nan") or b in (None, "", "nan"): continue
        a, b = float(a), float(b)
        if abs(b - a) > 1e-12: ds.append((b - a, i, doe[i]["ordem_nome"]))
    v = np.array([d[0] for d in ds])
    print(f"  {nome}: n = {len(v)} | média {v.mean():+.3f} | mediana {np.median(v):+.3f} | positivas {np.sum(v>0)}/{len(v)} | mín {v.min():+.2f} | máx {v.max():+.2f}")
    pac = np.array([d[0] for d in ds if d[2] == "p-a-c"])
    if len(pac): print(f"     só p-a-c: n = {len(pac)} | mediana {np.median(pac):+.3f} | positivas {np.sum(pac>0)}/{len(pac)}")
