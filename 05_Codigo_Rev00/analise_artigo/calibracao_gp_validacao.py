# Calibracao do GP na validacao interna (25/11/2026). Uso: python3 calibracao_gp_validacao.py 100. Nao usa o teste reservado. scikit-learn 1.7.2, numpy 2.2.6. Reproduz 58 de 60 RMSE do poster (|dif|<0,005).
import sys, os, warnings, json
warnings.filterwarnings("ignore")
A=os.path.dirname(os.path.abspath(__file__)); R=os.path.dirname(A); sys.path.insert(0,R)
import numpy as np, pandas as pd
from rev00 import atributos, experimento
from rev00.modelos import GPDose
base=experimento.carregar_base(f"{R}/doe/doe_rev00.csv", os.path.join(R,"..","03_OpenMC","trabalho","rev00","campanha","hstar10_refinado_poster_2026-11-15.csv"),"Hstar")
seqs=pd.read_csv(f"{R}/doe/sequencias.csv").drop(columns="sequencia").to_numpy()
coef=atributos.carregar_coeficientes(atributos.ARQ_COEFICIENTES)
dev=(base.conjunto=="desenv").to_numpy(); print("dev com dose:",dev.sum(), flush=True)
t=base[["t_c_r","t_a_r","t_p_r","t_c_e","t_a_e","t_p_e"]].to_numpy(); o=base.ordem.to_numpy()
pos={int(i):k for k,i in enumerate(base.id)}
n=int(sys.argv[1]); out=[]
for r in ("bruta","controle","fisica"):
  X=atributos.representacao(t,o,r,coef if r=="fisica" else None)
  for s in range(10):
    disp=[pos[int(i)] for i in seqs[s] if int(i) in pos]; tr=np.array(disp[:n])
    ev=np.setdiff1d(np.flatnonzero(dev),tr)
    for d in ("det_r","det_e"):
      y=base[f"y_{d}"].to_numpy(); sy=base[f"sy_{d}"].to_numpy()
      m=GPDose(semente=1000*(s+1)+n).fit(X[tr],o[tr],y[tr],sy[tr])
      mu,sl=m.predict(X[ev],o[ev],return_std=True)
      for i,k in enumerate(ev): out.append(dict(n=n,repr=r,seq=s+1,det=d,id=int(base.id[k]),y=y[k],sy=sy[k],mu=mu[i],s=sl[i]))
  print(r,"ok",flush=True)
pd.DataFrame(out).to_csv(os.path.join(A,f"calibracao_gp_pred_n{n}.csv"),index=False); print("FIM")
