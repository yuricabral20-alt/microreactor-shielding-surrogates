"""E7: NSGA-II com 5 sementes, sobre o substituto. Definições fixadas antes de rodar (03/12/2026, cerca de 20h50):
 GP congelado treinado nas 183 de desenvolvimento, um por detector, como em aprender.py otimizar (GPDose padrão, semente 0)
 pop 100, 200 gerações, sementes 1 a 5 (a 1 deve reproduzir a frente congelada), k = 1,645 e k = 0
 métricas: tamanho da frente, factíveis previstos, faixas de massa e volume, ordens, hipervolume com o ponto de
 referência congelado (1,1 vez o máximo de massa e volume das frentes factíveis congeladas com k = 1,645, 150 e 200 gerações)
Uso: python e7.py fisica|controle|bruta"""
import sys, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import comum
from rev00 import atributos, otimizacao
from rev00.modelos import GPDose
r = sys.argv[1]
b = comum.base_desenv(); coef = atributos.carregar_coeficientes(atributos.ARQ_COEFICIENTES)
t = b[comum.COLS_T].to_numpy(); o = b.ordem.to_numpy()
X = atributos.representacao(t, o, r, coef if r == "fisica" else None)
mods = {d: GPDose().fit(X, o, b[f"y_{d}"].to_numpy(), b[f"sy_{d}"].to_numpy()) for d in ("det_r", "det_e")}
t0 = time.time()
for k in (1.645, 0.0):
    for sem in range(1, 6):
        f = otimizacao.otimizar(mods, r, coef, pop=100, geracoes=200, semente=sem, k_sigma=k)
        f["semente"] = sem
        f.to_csv(f"e7_frente_{r}_k{k:g}_s{sem}.csv", index=False)
        print(f"{r} k={k:g} semente {sem}: {len(f)} pontos, {time.time()-t0:.0f} s", flush=True)
print("FIM", flush=True)
