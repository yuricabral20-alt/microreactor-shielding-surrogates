"""Item 28 (complemento): cobertura UNILATERAL no teste, y <= mu + 1,645*sd (sd latente, como na
validação E5 e na restrição do NSGA-II) e y <= mu + 1,645*sqrt(sd^2+sy^2). Nominal 0,95 (conjunta ~0,90).
Uso: python item28_unilateral.py <pred_gp.csv> <saida_prefixo>"""
import sys, os, numpy as np, pandas as pd
COD = os.path.expanduser("~/an/cod")
P = pd.read_csv(sys.argv[1]); pref = sys.argv[2]
doe = pd.read_csv(f"{COD}/doe/doe_rev00.csv")
P = P.merge(doe[["id", "ordem_nome"]], on="id")
P["c_lat"] = P.y <= P.mu + 1.645 * P.sd
P["c_tot"] = P.y <= P.mu + 1.645 * np.sqrt(P.sd**2 + P.sy**2)
g = P.groupby(["n", "det", "repr"])[["c_lat", "c_tot"]].mean()
g.round(3).to_csv(f"{pref}item28_unilateral_global.csv")
J = []
for col in ("c_lat", "c_tot"):
    j = P.pivot_table(index=["n", "seq", "repr", "id"], columns="det", values=col, aggfunc="first").dropna()
    J.append(j.all(axis=1).groupby(["n", "repr"]).mean().rename(col))
pd.concat(J, axis=1).round(3).to_csv(f"{pref}item28_unilateral_conjunta.csv")
o = P[P.n == P.n.max()].groupby(["ordem_nome", "det", "repr"]).agg(n=("c_lat", "size"), c_lat=("c_lat", "mean"), c_tot=("c_tot", "mean"))
o.round(3).to_csv(f"{pref}item28_unilateral_ordem.csv")
print(g.round(3).loc[P.n.max()]); print(pd.concat(J, axis=1).round(3).loc[P.n.max()])
