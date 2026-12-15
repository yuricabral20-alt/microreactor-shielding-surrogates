"""Variantes post hoc (itens 7, 8, 16): RMSE por (avaliação, n, seq, det) das variantes contra as representações
pré-especificadas (RMSE congelados de validação e teste). n = 25-100: diferença pareada nas 10 sequências
(mediana, vitórias da variante, Wilcoxon bicaudal, sem Holm). n = 183 (só teste): RMSE.
Uso: python analise_variantes.py <ph.csv> <modelo> <saida.csv>"""
import sys, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
COD = os.path.expanduser("~/an/cod/analise_artigo")
ph, mod, saida = sys.argv[1:4]
V = pd.read_csv(ph)
rv = V.groupby(["avaliacao", "n", "seq", "det", "repr"]).apply(lambda g: np.sqrt(((g.mu - g.y) ** 2).mean()), include_groups=False).rename("rmse").reset_index()
B = pd.concat([pd.read_csv(f"{COD}/validacao_congelada/metricas_validacao_congelado.csv"),
               pd.read_csv(f"{COD}/teste_reservado/metricas_teste_congelado.csv").assign(avaliacao="teste")])
B = B[(B.modelo == mod) & B.repr.isin(["bruta", "controle", "fisica"])][["avaliacao", "n", "seq", "det", "repr", "rmse"]]
R = pd.concat([rv, B]).pivot_table(index=["avaliacao", "n", "det", "seq"], columns="repr", values="rmse")
pares = [("fisica_volumes", "fisica"), ("fisica_perm1", "fisica"), ("fisica_perm2", "fisica"),
         ("fisica_volumes", "controle"), ("bruta_massa", "bruta"), ("bruta_volumes", "bruta"), ("bruta_massa", "controle"),
         ("controle_interacoes", "controle"), ("controle_sem_produtos", "controle"), ("controle_interacoes", "bruta")]
out = []
for (av, n, det), g in R.groupby(level=[0, 1, 2]):
    for a, b in pares:
        if a not in g or b not in g: continue
        x = (g[a] - g[b]).dropna().to_numpy()
        lin = {"avaliacao": av, "n": n, "det": det, "variante": a, "contra": b, "rmse_var": g[a].median(), "rmse_ref": g[b].median(), "dif_mediana": np.median(x)}
        if len(x) > 1: lin.update(vitorias_var=int((x < 0).sum()), p_wilcoxon=wilcoxon(x).pvalue if np.any(x != 0) else 1.0)
        out.append(lin)
O = pd.DataFrame(out); O.round(4).to_csv(saida, index=False)
print(O.round(3).to_string(index=False))
