"""W8 (post hoc): CatBoost com perda Tweedie (ligação log) contra o CatBoost congelado (RMSE em log10),
por representação, e contrastes física − controle e física − bruta dentro do Tweedie.
n = 25-100: diferença pareada nas 10 sequências (mediana, vitórias, Wilcoxon, sem Holm). n = 183: um ajuste.
Uso: python analise_tweedie.py <ph_tw.csv> <saida.csv>"""
import sys, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
COD = os.path.expanduser("~/an/cod/analise_artigo")
ph, saida = sys.argv[1:3]
V = pd.read_csv(ph)
rv = V.groupby(["avaliacao", "n", "seq", "det", "repr"]).apply(lambda g: np.sqrt(((g.mu - g.y) ** 2).mean()), include_groups=False).rename("rmse").reset_index()
rv["repr"] = "tw_" + rv["repr"]
B = pd.concat([pd.read_csv(f"{COD}/validacao_congelada/metricas_validacao_congelado.csv"),
               pd.read_csv(f"{COD}/teste_reservado/metricas_teste_congelado.csv").assign(avaliacao="teste")])
B = B[(B.modelo == "catboost") & B.repr.isin(["bruta", "controle", "fisica"])][["avaliacao", "n", "seq", "det", "repr", "rmse"]]
R = pd.concat([rv, B]).pivot_table(index=["avaliacao", "n", "det", "seq"], columns="repr", values="rmse")
pares = [("tw_bruta", "bruta"), ("tw_controle", "controle"), ("tw_fisica", "fisica"),
         ("tw_fisica", "tw_controle"), ("tw_fisica", "tw_bruta"), ("fisica", "controle"), ("fisica", "bruta")]
out = []
for (av, n, det), g in R.groupby(level=[0, 1, 2]):
    for a, b in pares:
        if a not in g or b not in g: continue
        x = (g[a] - g[b]).dropna().to_numpy()
        if len(x) == 0: continue
        lin = {"avaliacao": av, "n": n, "det": det, "variante": a, "contra": b, "rmse_var": g[a].median(), "rmse_ref": g[b].median(), "dif_mediana": np.median(x), "k": len(x)}
        if len(x) > 1: lin.update(vitorias_var=int((x < 0).sum()), p_wilcoxon=wilcoxon(x).pvalue if np.any(x != 0) else 1.0)
        out.append(lin)
O = pd.DataFrame(out); O.round(4).to_csv(saida, index=False)
print(O.round(3).to_string(index=False))
