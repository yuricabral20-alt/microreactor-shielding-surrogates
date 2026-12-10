"""Análise das frentes do NSGA-II e ordem das confirmações (plano congelado, seções 4.6 e 5.2).

Não altera o código congelado. Lê as frentes gravadas por aprender.py otimizar e
confirmacoes, e grava:
  - convergencia_hipervolume.csv : hipervolume com 150 e 200 gerações (k = 1,645)
  - resumo_frentes.csv           : tamanho e faixas de massa e volume de cada frente
  - otim_k1645_g200/confirmacoes_20.csv reescrito com a coluna ordem_execucao
Uso: python3 analisar_frentes.py   (na pasta analise_artigo)
"""
import os

import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV

A = os.path.dirname(os.path.abspath(__file__))
REPRS = ("fisica", "controle", "bruta")


def ler(pasta, r):
    f = os.path.join(A, pasta, f"frente_{r}.csv")
    return pd.read_csv(f) if os.path.isfile(f) else pd.DataFrame()


def factiveis(df):
    if df.empty:
        return df
    return df[(df["g_det_r"] <= 0) & (df["g_det_e"] <= 0)]


# Ponto de referência comum: 10 % acima do maior valor de massa e de volume entre
# todas as frentes factíveis com k = 1,645 (150 e 200 gerações, três representações).
todas = pd.concat([factiveis(ler(p, r)) for p in ("otim_k1645_g150", "otim_k1645_g200") for r in REPRS])
ref = 1.1 * todas[["massa_t", "volume_m3"]].max().to_numpy()
hv = HV(ref_point=ref)

linhas = []
for r in REPRS:
    v = {}
    for g, p in ((150, "otim_k1645_g150"), (200, "otim_k1645_g200")):
        f = factiveis(ler(p, r))
        v[g] = float(hv(f[["massa_t", "volume_m3"]].to_numpy())) if len(f) else 0.0
        v[f"n{g}"] = len(f)
    linhas.append({"repr": r, "n_frente_150": v["n150"], "n_frente_200": v["n200"],
                   "hv_150": v[150], "hv_200": v[200],
                   "dif_relativa": (v[200] - v[150]) / v[200] if v[200] else np.nan})
conv = pd.DataFrame(linhas)
conv.attrs["ref"] = ref
conv.to_csv(os.path.join(A, "convergencia_hipervolume.csv"), index=False)
print("ponto de referência (t, m3):", np.round(ref, 1))
print(conv.round(4).to_string(index=False))

res = []
for k, p in (("1,645", "otim_k1645_g200"), ("0", "otim_k0_g200")):
    for r in REPRS:
        f = ler(p, r)
        ff = factiveis(f)
        res.append({"k": k, "repr": r, "n_frente": len(f), "n_factivel_previsto": len(ff),
                    "massa_min_t": ff["massa_t"].min() if len(ff) else np.nan,
                    "massa_max_t": ff["massa_t"].max() if len(ff) else np.nan,
                    "volume_min_m3": ff["volume_m3"].min() if len(ff) else np.nan,
                    "volume_max_m3": ff["volume_m3"].max() if len(ff) else np.nan,
                    "ordens": ",".join(str(int(o)) for o in sorted(ff["ordem"].unique())) if len(ff) else ""})
resumo = pd.DataFrame(res)
resumo.to_csv(os.path.join(A, "resumo_frentes.csv"), index=False)
print(resumo.round(1).to_string(index=False))

# Ordem de execução (seção 5.2): dentro de cada frente, menor volume, maior volume e
# depois os intermediários em volume crescente; frentes alternadas física, controle, bruta.
arq = os.path.join(A, "otim_k1645_g200", "confirmacoes_20.csv")
sel = pd.read_csv(arq)
filas = {}
for r in REPRS:
    g = sel[sel["repr"] == r].sort_values("volume_m3")
    idx = list(g.index)
    filas[r] = idx[:1] + idx[-1:] + idx[1:-1] if len(idx) > 1 else idx
ordem, k = [], 0
while any(filas.values()):
    for r in REPRS:
        if filas[r]:
            ordem.append(filas[r].pop(0))
sel["ordem_execucao"] = 0
for i, ix in enumerate(ordem, start=1):
    sel.loc[ix, "ordem_execucao"] = i
sel = sel.sort_values("ordem_execucao")
sel.to_csv(arq, index=False)
cols = ["ordem_execucao", "id_confirmacao", "repr", "ordem", "massa_t", "volume_m3",
        "mu_det_r", "sigma_det_r", "mu_det_e", "sigma_det_e"]
print(sel[cols].round(3).to_string(index=False))
