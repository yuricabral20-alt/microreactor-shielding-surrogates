"""Itens 18 e 20 (post hoc, teste): comparações entre representações repetidas com filtros, só na avaliação
(modelos não reajustados): (a) todos os casos; (b) rótulos com RSD < 50 % no detector; (c) sem as ordens
C-P-S e P-C-S (c-p-a e p-c-a no código). n = 25, 50, 100: diferença pareada de RMSE nas 10 sequências
(mediana, vitórias, Wilcoxon bicaudal). n = 183: bootstrap dos casos (B = 10 000, IC 95 %).
Uso: python filtros_teste.py <pred1.csv> [pred2.csv] <saida.csv>"""
import sys, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
COD = os.path.expanduser("~/an/cod")
*ents, saida = sys.argv[1:]
P = pd.concat([pd.read_csv(f) for f in ents if os.path.exists(f)])
doe = pd.read_csv(f"{COD}/doe/doe_rev00.csv"); P = P.merge(doe[["id", "ordem_nome"]], on="id")
P["rsd"] = P.sy * np.log(10) * 100; P["e2"] = (P.mu - P.y) ** 2
filtros = {"todos": lambda d: d, "rsd<50": lambda d: d[d.rsd < 50],
           "sem_CPS_PCS": lambda d: d[~d.ordem_nome.isin(["c-p-a", "p-c-a"])]}
pares = [("fisica", "controle"), ("fisica", "bruta"), ("controle", "bruta")]
rng = np.random.default_rng(11); out = []
for fn, f in filtros.items():
    Q = f(P)
    for (mod, det), g in Q.groupby(["modelo", "det"]):
        for n, h in g.groupby("n"):
            R = h.groupby(["seq", "repr"]).e2.mean().pipe(np.sqrt).unstack("repr")
            ncas = h[h.repr == "fisica"].groupby("seq").size().median()
            for a, b in pares:
                if a not in R or b not in R: continue
                lin = {"filtro": fn, "modelo": mod, "det": det, "n": n, "par": f"{a}-{b}", "n_casos": ncas,
                       "rmse_a": R[a].median(), "rmse_b": R[b].median()}
                if R.shape[0] > 1:
                    dlt = (R[a] - R[b]).to_numpy(); lin.update(dif_mediana=np.median(dlt), vitorias_a=int((dlt < 0).sum()),
                        p_wilcoxon=wilcoxon(dlt).pvalue if np.any(dlt != 0) else 1.0)
                else:
                    W = h.pivot_table(index="id", columns="repr", values="e2")[[a, b]].dropna().to_numpy()
                    i = rng.integers(0, len(W), (10000, len(W)))
                    bs = np.sqrt(W[i, 0].mean(1)) - np.sqrt(W[i, 1].mean(1))
                    lin.update(dif_mediana=np.sqrt(W[:, 0].mean()) - np.sqrt(W[:, 1].mean()),
                               ic_inf=np.percentile(bs, 2.5), ic_sup=np.percentile(bs, 97.5))
                out.append(lin)
O = pd.DataFrame(out); O.round(4).to_csv(saida, index=False)
print(O[O.n == O.n.max()].round(3).to_string(index=False))
