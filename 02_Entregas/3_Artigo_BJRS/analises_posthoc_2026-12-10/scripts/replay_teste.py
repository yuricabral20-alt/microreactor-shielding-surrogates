"""Reexecução determinística da avaliação congelada no teste (mesmo laço de rev00/experimento.rodar,
mesmas sementes e modelos), gravando as previsões caso a caso (média e, no GP, desvio-padrão latente).
Não grava trava, não altera código congelado. Confere o RMSE contra metricas_teste_congelado.csv.
Uso: python replay_teste.py <modelo: gp|catboost> <saida.csv> [lista de n, ex. 200]"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
COD = os.path.expanduser("~/an/cod"); sys.path.insert(0, COD)
from rev00 import atributos, experimento, geometria
from rev00.modelos import CatBoostDose, GPDose, metricas

nm, saida = sys.argv[1], sys.argv[2]
base = experimento.carregar_base(f"{COD}/doe/doe_rev00.csv",
    os.path.expanduser("~/an/openmc/trabalho/rev00/campanha/hstar10_refinado_poster_2026-11-15.csv"), "Hstar")
seqs = pd.read_csv(f"{COD}/doe/sequencias.csv").drop(columns="sequencia").to_numpy()
coef = atributos.carregar_coeficientes(f"{COD}/rev00/coeficientes.json")
t_all = base[list(geometria.COLUNAS_T)].to_numpy(); o_all = base["ordem"].to_numpy(); ids = base["id"].to_numpy()
pos = {int(i): k for k, i in enumerate(ids)}
dev = base["conjunto"].to_numpy() == "desenv"; tes = np.flatnonzero(base["conjunto"].to_numpy() == "teste")
X = {r: atributos.representacao(t_all, o_all, r, coef if r == "fisica" else None) for r in ("bruta", "controle", "fisica")}
for b in atributos.BLOCOS_ABLACAO: X[f"fisica_sem_{b}"] = atributos.remover_bloco(X["fisica"], b)
PARTS = saida + '.partes'; os.makedirs(PARTS, exist_ok=True)
NS = tuple(int(x) for x in sys.argv[3].split(",")) if len(sys.argv) > 3 else (25, 50, 100, 200)
for n in NS:
    n_seq = 1 if n >= dev.sum() else len(seqs)
    for s in range(n_seq):
        parte = f'{PARTS}/n{n}_s{s+1}.csv'
        if os.path.exists(parte): continue
        linhas = []
        disp = [pos[int(i)] for i in seqs[s] if int(i) in pos]
        tr = np.array(disp) if n >= dev.sum() else np.array(disp[:n])
        for d in ("det_r", "det_e"):
            y, sy = base[f"y_{d}"].to_numpy(), base[f"sy_{d}"].to_numpy()
            semente = 1000 * (s + 1) + n
            for r, Xr in X.items():
                mod = (GPDose(semente=semente) if nm == "gp" else CatBoostDose(semente=semente)).fit(Xr[tr], o_all[tr], y[tr], sy[tr])
                m, sd = mod.predict(Xr[tes], o_all[tes], return_std=True)
                for k, j in enumerate(tes):
                    linhas.append({"n": n, "seq": s + 1, "det": d, "modelo": nm, "repr": r, "id": int(ids[j]),
                                   "y": y[j], "sy": sy[j], "mu": m[k], "sd": sd[k],
                                   "hp": str(getattr(mod, "hp", ""))})
        pd.DataFrame(linhas).to_csv(parte + '.tmp', index=False); os.replace(parte + '.tmp', parte)
        print(n, s + 1, flush=True)
import glob
pd.concat([pd.read_csv(f) for f in sorted(glob.glob(PARTS + '/*.csv'))]).to_csv(saida, index=False)
