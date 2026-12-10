"""Seleção das confirmações após o desvio D13 (registrado em 25/11/2026, antes de qualquer
confirmação no OpenMC). Substitui a seleção 7/7/6 do R6.

Regra: 3 projetos por frente (menor volume, maior volume e o mais próximo do volume central),
nas 6 frentes (física, controle e bruta, com k = 1,645 e k = 0), 18 no total. A escolha usa a
função congelada otimizacao._espacados (espaçamento uniforme em volume, extremos incluídos).

Ordem de execução: rodada 1 com o menor volume das 6 frentes, rodada 2 com o maior volume,
rodada 3 com o central. Dentro de cada rodada, física, controle e bruta com k = 1,645 e depois
as mesmas com k = 0.

Saídas (pasta analise_artigo):
  confirmacoes_18.csv           lista com previsões do GP e ordem de execução
  doe_confirmacoes_d13.csv      mesmo formato de doe/doe_rev00.csv, ids 1001 a 1018, para rodar.py estagio2
"""
import os
import sys

import numpy as np
import pandas as pd

A = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(A))
from rev00 import geometria, otimizacao  # noqa: E402

REPRS = ("fisica", "controle", "bruta")
FRENTES = [("1,645", "otim_k1645_g200"), ("0", "otim_k0_g200")]

partes = []
for k, pasta in FRENTES:
    for r in REPRS:
        f = pd.read_csv(os.path.join(A, pasta, f"frente_{r}.csv"))
        sel = otimizacao._espacados(f, 3).sort_values("volume_m3").reset_index(drop=True)
        sel["posicao"] = ["menor_volume", "central", "maior_volume"][: len(sel)]
        sel["k"] = k
        partes.append(sel)
todas = pd.concat(partes, ignore_index=True)

rodada = {"menor_volume": 1, "maior_volume": 2, "central": 3}
ordem_k = {"1,645": 0, "0": 1}
ordem_r = {r: i for i, r in enumerate(REPRS)}
todas["chave"] = (todas["posicao"].map(rodada) * 100 + todas["k"].map(ordem_k) * 10
                  + todas["repr"].map(ordem_r))
todas = todas.sort_values("chave").drop(columns="chave").reset_index(drop=True)
todas.insert(0, "ordem_execucao", np.arange(1, len(todas) + 1))
todas.insert(1, "id", 1000 + todas["ordem_execucao"])
todas.to_csv(os.path.join(A, "confirmacoes_18.csv"), index=False)

T = list(geometria.COLUNAS_T)
doe = todas[["id"] + T + ["ordem"]].copy()
doe.insert(1, "conjunto", "confirmacao")
doe.insert(3, "ordem_nome", [geometria.NOMES_ORDENS[int(o)] for o in doe["ordem"]])
doe = doe[["id", "conjunto", "ordem", "ordem_nome"] + T]
doe["T_r"] = doe[["t_c_r", "t_a_r", "t_p_r"]].sum(axis=1)
doe["T_e"] = doe[["t_c_e", "t_a_e", "t_p_e"]].sum(axis=1)
doe["massa_t"] = [geometria.massa_t(row[T].to_numpy(float), int(row["ordem"])) for _, row in doe.iterrows()]
doe["volume_m3"] = [geometria.volume_total_m3(row[T].to_numpy(float), int(row["ordem"])) for _, row in doe.iterrows()]
doe.to_csv(os.path.join(A, "doe_confirmacoes_d13.csv"), index=False)

# conferência: massa e volume recalculados batem com os da frente
dm = np.abs(doe["massa_t"].to_numpy() - todas["massa_t"].to_numpy()).max()
dv = np.abs(doe["volume_m3"].to_numpy() - todas["volume_m3"].to_numpy()).max()
print(f"conferência massa |dif| máx {dm:.2e} t, volume |dif| máx {dv:.2e} m3")
cols = ["ordem_execucao", "id", "k", "repr", "posicao", "ordem", "massa_t", "volume_m3",
        "mu_det_r", "sigma_det_r", "mu_det_e", "sigma_det_e"]
print(todas[cols].round(3).to_string(index=False))
