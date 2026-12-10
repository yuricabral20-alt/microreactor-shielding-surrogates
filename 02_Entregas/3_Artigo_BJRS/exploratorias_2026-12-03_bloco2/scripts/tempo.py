import time, warnings; warnings.filterwarnings("ignore")
import comum, numpy as np
from rev00 import atributos, otimizacao
from rev00.modelos import GPDose, CatBoostDose
b = comum.base_desenv(); seqs = comum.sequencias(); coef = atributos.carregar_coeficientes(atributos.ARQ_COEFICIENTES)
t = b[comum.COLS_T].to_numpy(); o = b.ordem.to_numpy(); X = atributos.representacao(t, o, "fisica", coef)
for n, s, tr, ev in comum.divisoes(b, seqs, (100,)):
    t0 = time.time(); CatBoostDose(semente=1000*(s+1)+n).fit(X[tr], o[tr], b.y_det_r.to_numpy()[tr]); print("CatBoost n=100:", round(time.time()-t0, 1), "s"); break
for n, s, tr, ev in comum.divisoes(b, seqs, (25,)):
    t0 = time.time(); CatBoostDose(semente=1000*(s+1)+n).fit(X[tr], o[tr], b.y_det_r.to_numpy()[tr]); print("CatBoost n=25:", round(time.time()-t0, 1), "s"); break
mods = {d: GPDose().fit(X, o, b[f"y_{d}"].to_numpy(), b[f"sy_{d}"].to_numpy()) for d in ("det_r", "det_e")}
t0 = time.time(); f = otimizacao.otimizar(mods, "fisica", coef, pop=100, geracoes=10, semente=1); print("NSGA-II 10 geracoes:", round(time.time()-t0, 1), "s")
