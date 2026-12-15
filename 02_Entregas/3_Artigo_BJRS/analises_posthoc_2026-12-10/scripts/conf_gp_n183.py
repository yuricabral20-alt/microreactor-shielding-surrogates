"""Confere se a divergência do replay do GP (n = 183, axial, física: 0,529 contra 0,547 congelado) some com BLAS de 1 thread."""
import os, sys, warnings, numpy as np, pandas as pd
COD=os.path.expanduser("~/an/cod"); sys.path.insert(0,COD); warnings.filterwarnings("ignore")
from rev00 import atributos, experimento, geometria
from rev00.modelos import GPDose
RES=os.path.expanduser("~/an/openmc/trabalho/rev00/campanha/hstar10_refinado_poster_2026-11-15.csv")
base=experimento.carregar_base(f"{COD}/doe/doe_rev00.csv",RES,"Hstar"); coef=atributos.carregar_coeficientes(atributos.ARQ_COEFICIENTES)
C=list(geometria.COLUNAS_T); dev=base[base.conjunto=="desenv"]; te=base[base.conjunto=="teste"]
for r in ("fisica","bruta","controle"):
    X=atributos.representacao(dev[C].to_numpy(),dev.ordem.to_numpy(),r,coef if r=="fisica" else None)
    Xt=atributos.representacao(te[C].to_numpy(),te.ordem.to_numpy(),r,coef if r=="fisica" else None)
    for d in ("det_r","det_e"):
        ok=te[f"y_{d}"].notna().to_numpy()
        m=GPDose(ard=True,categ="produto").fit(X,dev.ordem.to_numpy(),dev[f"y_{d}"].to_numpy(),dev[f"sy_{d}"].to_numpy())
        mu=m.predict(Xt[ok],te.ordem.to_numpy()[ok]); mu=mu[0] if isinstance(mu,tuple) else mu
        print(r,d,"n_teste",ok.sum(),"RMSE",round(float(np.sqrt(np.mean((mu-te[f'y_{d}'].to_numpy()[ok])**2))),4),flush=True)
