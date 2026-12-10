"""Série acumulada da taxa de H*(10) por statepoint, só leitura (sem transporte).

Para cada rodada e cada statepoint (cumulativo desde o lote 1):
  E_p = media do tally dose_<det>_<p> / V_esfera x S(P/QF) x sitios_por_fonte x 3600/1e9   [mSv/h]
  R_p = razao espectral ICRP 74 / ICRP 116 (mesma função de 05_Codigo_Rev00/hstar10.py)
  H   = soma_p E_p R_p,  RSD de H = sqrt(soma (E_p R_p rsd_p)^2) / H  (regra do hstar10.py)
Os valores do último statepoint devem reproduzir hstar10_confirmacao.csv (verificação).
Uso (no contêiner): python3 serie_hstar.py SAIDA_CSV PASTA_RUN [PASTA_RUN ...]
"""
import csv, glob, importlib.util, json, math, os, sys
import h5py, numpy as np

COD = "/work/05_Codigo_Rev00"
spec = importlib.util.spec_from_file_location("hstar10", os.path.join(COD, "hstar10.py"))
hs = importlib.util.module_from_spec(spec); spec.loader.exec_module(hs)

est = json.load(open("/work/03_OpenMC/trabalho/rev00/estagio1/estagio1_resumo.json"))
S = est["S_por_s"]["P_QF"]
SITIOS = est["fonte_superficie"]["sitios_por_fonte"]
V = 4.0 / 3.0 * math.pi * 22.9 ** 3
K = S * SITIOS * 3600.0 / 1e9 / V


def tally(sp, nome):
    for k in sp["tallies"]:
        if k.startswith("tally ") and sp["tallies"][k]["name"][()].decode() == nome:
            t = sp["tallies"][k]
            N = int(t["n_realizations"][()])
            r = t["results"][()]
            s, s2 = float(r.reshape(-1, 2)[0, 0]), float(r.reshape(-1, 2)[0, 1])
            m = s / N
            var = (s2 / N - m * m) / (N - 1) if N > 1 else float("nan")
            return m, math.sqrt(max(var, 0.0)), N
    raise KeyError(nome)


saida = sys.argv[1]
linhas = []
for pasta in sys.argv[2:]:
    F, T = hs.filtros(os.path.join(pasta, "tallies.xml"))
    sps = sorted(glob.glob(os.path.join(pasta, "statepoint.*.h5")), key=lambda p: int(p.split(".")[-2]))
    rotulo = os.path.relpath(pasta, "/work/03_OpenMC/trabalho")
    for arq in sps:
        with h5py.File(arq, "r") as sp:
            lin = {"rodada": rotulo, "lotes": int(arq.split(".")[-2])}
            for det in ("det_r", "det_e"):
                h, var, e_tot, ok = 0.0, 0.0, 0.0, True
                for p in ("n", "g"):
                    m, sd, N = tally(sp, f"dose_{det}_{p}")
                    E = m * K
                    e_tot += E
                    if E > 0:
                        R, _ = hs.razao(sp, F, T, det, p)
                        if not math.isfinite(R):
                            ok = False; continue
                        Hp = E * R
                        h += Hp
                        var += (Hp * sd / m) ** 2
                lin["n_realizacoes"] = N
                lin[f"{det}_E_mSv_h"] = e_tot
                lin[f"{det}_H_mSv_h"] = h if ok else float("nan")
                lin[f"{det}_rsd_H"] = math.sqrt(var) / h if h > 0 and ok else float("nan")
                lin[f"{det}_log10_H"] = math.log10(h) if h > 0 and ok else float("nan")
            linhas.append(lin)
    print(rotulo, len(sps), "statepoints", flush=True)
cols = ["rodada", "lotes", "n_realizacoes"] + [f"{d}_{c}" for d in ("det_r", "det_e") for c in ("E_mSv_h", "H_mSv_h", "rsd_H", "log10_H")]
with open(saida, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(linhas)
print("FIM", len(linhas), "linhas em", saida)
