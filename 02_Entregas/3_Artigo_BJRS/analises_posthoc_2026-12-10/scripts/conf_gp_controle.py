import os, sys, warnings, numpy as np, pandas as pd
COD=os.path.expanduser("~/an/cod"); sys.path.insert(0,COD); warnings.filterwarnings("ignore")
from rev00 import atributos, experimento, geometria
from rev00.modelos import GPDose
RES=os.path.expanduser("~/an/openmc/trabalho/rev00/campanha/hstar10_refinado_poster_2026-11-15.csv")
base=experimento.carregar_base(f"{COD}/doe/doe_rev00.csv",RES,"Hstar"); coef=atributos.carregar_coeficientes(atributos.ARQ_COEFICIENTES)
dev=base[base.conjunto=="desenv"]; t=dev[list(geometria.COLUNAS_T)].to_numpy(); o=dev.ordem.to_numpy()
for r in sys.argv[1:]:
    X=atributos.representacao(t,o,r,coef if r=="fisica" else None)
    F=pd.read_csv(f"{COD}/analise_artigo/otim_k1645_g200/frente_{r}.csv")
    tf=F[list(geometria.COLUNAS_T)].to_numpy(); of=F.ordem.to_numpy(); Xf=atributos.representacao(tf,of,r,coef if r=="fisica" else None)
    for d in ("det_r","det_e"):
        m=GPDose(ard=True,categ="produto").fit(X,o,dev[f"y_{d}"].to_numpy(),dev[f"sy_{d}"].to_numpy())
        mu,s=m.predict(Xf,of,return_std=True)
        print(r,d,"max|dmu|",round(float(np.abs(mu-F[f"mu_{d}"]).max()),4),"max|dsd|",round(float(np.abs(s-F[f"sigma_{d}"]).max()),4))
