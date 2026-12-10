#!/usr/bin/env python3
"""H*(10) por configuração, a partir dos espectros já gravados (sem novo transporte).

Para cada detector e partícula: H_p = D_p x R_p, com
  R_p = soma_i phi_i h*(E_i) / soma_i phi_i e(E_i),
em que phi_i é o espectro (tally espectro_<det>_<p>), h* vem da ICRP 74
(rev00/icrp74_hstar10.py) e e(E) é o coeficiente de dose efetiva usado no próprio
tally de dose (ICRP-116 AP, lido do tallies.xml). D_p é a dose efetiva já
normalizada (P/(QF)) do resultado da campanha. A razão cancela quase todo o erro
de discretização em grupos. Incerteza: a mesma incerteza relativa de D_p em cada
componente (a flutuação de R_p é desprezada; declarar).

Usa o estado da CAMPANHA (resultado_campanha.json, se existir; senão resultado.json)
e o statepoint com o número de lotes correspondente.

Uso: python3 hstar10.py CAMPANHA_DIR SAIDA.csv [--atual]
  --atual: usa resultado.json e o último statepoint (dados refinados).
"""
import csv
import glob
import importlib.util
import json
import math
import os
import sys
import xml.etree.ElementTree as ET

import h5py
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("icrp74", os.path.join(AQUI, "rev00", "icrp74_hstar10.py"))
icrp74 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(icrp74)
COEF = {"n": (np.array(icrp74.NEUTRONS_MEV) * 1e6, np.array(icrp74.NEUTRONS_H10)),
        "g": (np.array(icrp74.FOTONS_MEV) * 1e6, np.array(icrp74.FOTONS_H10))}


def interp_loglog(e, x, y):
    """Interpolação log-log; fora da tabela, mantém o valor da ponta."""
    e = np.clip(e, x[0], x[-1])
    return np.exp(np.interp(np.log(e), np.log(x), np.log(y)))


def filtros(tallies_xml):
    raiz = ET.parse(tallies_xml).getroot()
    F = {f.get("id"): f for f in raiz.findall("filter")}
    T = {t.get("name"): t.find("filters").text.split() for t in raiz.findall("tally")}
    return F, T


def razao(sp, F, T, det, p):
    """R_p = soma phi h* / soma phi e, e fração da dose efetiva fora da tabela ICRP 74."""
    fe = [F[i] for i in T[f"espectro_{det}_{p}"] if F[i].get("type") == "energy"][0]
    fd = [F[i] for i in T[f"dose_{det}_{p}"] if F[i].get("type") == "energyfunction"][0]
    bordas = np.array(fe.find("bins").text.split(), float)
    ef = np.array(fd.find("energy").text.split(), float)
    yf = np.array(fd.find("y").text.split(), float)
    lo = np.maximum(bordas[:-1], 1e-5)
    meio = np.sqrt(lo * bordas[1:])
    e_coef = np.exp(np.interp(np.log(meio), np.log(ef), np.log(yf)))
    h_coef = interp_loglog(meio, *COEF[p])
    nome = f"espectro_{det}_{p}"
    for k in sp["tallies"]:
        if k.startswith("tally ") and sp["tallies"][k]["name"][()].decode() == nome:
            t = sp["tallies"][k]
            phi = t["results"][:, 0, 0] / t["n_realizations"][()]
            break
    den = np.sum(phi * e_coef)
    if den <= 0:
        return float("nan"), float("nan")
    x0, x1 = COEF[p][0][0], COEF[p][0][-1]
    fora = np.sum((phi * e_coef)[(meio < x0) | (meio > x1)]) / den
    return float(np.sum(phi * h_coef) / den), float(fora)


def main():
    camp, saida = sys.argv[1], sys.argv[2]
    atual = "--atual" in sys.argv
    linhas = []
    for pasta in sorted(glob.glob(os.path.join(camp, "run_*", "producao"))):
        arq = os.path.join(pasta, "resultado.json" if atual else "resultado_campanha.json")
        if not os.path.exists(arq):
            arq = os.path.join(pasta, "resultado.json")
        if not os.path.exists(arq):
            continue
        r = json.load(open(arq, encoding="utf-8"))
        sp_arq = os.path.join(pasta, f"statepoint.{r['lotes_executados']}.h5")
        if not os.path.exists(sp_arq):
            print("sem statepoint:", sp_arq)
            continue
        F, T = filtros(os.path.join(pasta, "tallies.xml"))
        lin = {"id": int(r["id"])}
        with h5py.File(sp_arq, "r") as sp:
            for det in ("det_r", "det_e"):
                d = r["doses"]["P_QF"][det]
                h, var, fora_max = 0.0, 0.0, 0.0
                ok = True
                for p in ("n", "g"):
                    D = d[f"{p}_mSv_h"]
                    if D > 0:
                        R, fora = razao(sp, F, T, det, p)
                        if not math.isfinite(R):
                            ok = False
                            continue
                        Hp = D * R
                        h += Hp
                        var += (Hp * d[f"rsd_{p}"]) ** 2
                        lin[f"{det}_R_{p}"] = R
                        fora_max = max(fora_max, fora)
                lin[f"{det}_total_mSv_h_Hstar"] = h
                rsd = math.sqrt(var) / h if h > 0 else float("nan")
                lin[f"{det}_rsd_Hstar"] = rsd
                lin[f"{det}_log10_Hstar"] = math.log10(h) if h > 0 and ok else float("nan")
                lin[f"{det}_dp_log10_Hstar"] = rsd / math.log(10) if h > 0 and ok else float("nan")
                lin[f"{det}_razao_H_E"] = h / d["total_mSv_h"] if d["total_mSv_h"] > 0 else float("nan")
                lin[f"{det}_fracao_fora_tabela"] = fora_max
        linhas.append(lin)
    cols = sorted({k for l in linhas for k in l}, key=lambda c: (c != "id", c))
    with open(saida, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(linhas)
    print(len(linhas), "configurações em", saida)


if __name__ == "__main__":
    main()
