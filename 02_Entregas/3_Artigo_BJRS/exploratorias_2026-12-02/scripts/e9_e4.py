"""E9 (piso de ruído na validação) e E4 (Holm com família de 24 e t corrigido de Nadeau e Bengio). Só validação, mais o recálculo do Holm de 24 com os p do teste já relatados."""
import sys; sys.path.insert(0, "/home/claude/expl/scripts"); sys.path.insert(0, "/home/claude/expl/cod")
import numpy as np, pandas as pd
from scipy import stats
import comum
from rev00.estatistica import holm, comparacoes_pareadas
pd.set_option("display.width", 200)
df = pd.read_csv(comum.VAL)
b = comum.base_desenv()
# ---------- E9 ----------
# piso congelado (RSD/ln10) já está no CSV; recalculo o lognormal e confiro o congelado
seqs = comum.sequencias()
rsd = {d: b[f"sy_{d}"].to_numpy() * np.log(10) for d in ("det_r", "det_e")}
lin = []
for n, s, tr, ev in comum.divisoes(b, seqs):
    for d in ("det_r", "det_e"):
        sy = b[f"sy_{d}"].to_numpy()[ev]
        sl = np.sqrt(np.log1p(rsd[d][ev] ** 2)) / np.log(10)
        lin.append(dict(n=n, seq=s + 1, det=d, piso_rsd=np.sqrt(np.mean(sy ** 2)), piso_lognormal=np.sqrt(np.mean(sl ** 2))))
pisos = pd.DataFrame(lin)
chk = df[(df.modelo == "gp") & (df.repr == "bruta")].merge(pisos, on=["n", "seq", "det"])
print("E9 conferência do piso congelado: máx |dif| =", float(np.max(np.abs(chk.piso_ruido_log10 - chk.piso_rsd))))
e9 = df[df.repr.isin(["bruta", "controle", "fisica"])].merge(pisos, on=["n", "seq", "det"])
e9["frac_mse_rsd"] = e9.piso_rsd ** 2 / e9.rmse ** 2
e9["frac_mse_logn"] = e9.piso_lognormal ** 2 / e9.rmse ** 2
t9 = e9.groupby(["det", "n", "modelo", "repr"]).agg(rmse_med=("rmse", "median"), piso_rsd=("piso_rsd", "median"),
        piso_logn=("piso_lognormal", "median"), frac_rsd=("frac_mse_rsd", "median"), frac_logn=("frac_mse_logn", "median")).reset_index()
print("\nE9: mediana sobre as 10 sequências (log10)"); print(t9.round(3).to_string(index=False))
t9.to_csv("/home/claude/expl/saida/e9_piso_ruido.csv", index=False)
# RSD dos rótulos de desenvolvimento (descritivo)
for d in ("det_r", "det_e"):
    r = rsd[d]; print(f"RSD dos 183 rótulos {d}: P10 {np.percentile(r,10):.0%} P50 {np.median(r):.0%} P90 {np.percentile(r,90):.0%}; >30 %: {np.mean(r>0.3):.0%}")
# ---------- E4 ----------
reps = []
for bb in ("controle", "bruta"):
    reps.append(comparacoes_pareadas(df, "fisica", bb))
val = pd.concat(reps, ignore_index=True)
val["p_holm_12"] = val["p_holm"]
ok = val.p_wilcoxon.notna()
val.loc[ok, "p_holm_24"] = holm(val.loc[ok, "p_wilcoxon"])
# Nadeau e Bengio: t = média(d) / sqrt((1/J + n2/n1) * s^2), gl = J-1
nb = []
for _, r in val.iterrows():
    a, bb = r.comparacao.split(" - ")
    g = df[(df.n == r.n) & (df.det == r.det) & (df.modelo == r.modelo)]
    pa = g[g.repr == a].set_index("seq").rmse; pb = g[g.repr == bb].set_index("seq").rmse
    dif = (pa - pb.loc[pa.index]).to_numpy(); J = len(dif); n1 = r.n; n2 = 183 - r.n
    t = dif.mean() / np.sqrt((1 / J + n2 / n1) * dif.var(ddof=1))
    nb.append(2 * stats.t.sf(abs(t), J - 1))
val["p_nb"] = nb
for comp, g in val.groupby("comparacao"):
    val.loc[g.index, "p_nb_holm_12"] = holm(g.p_nb)
val["p_nb_holm_24"] = holm(val.p_nb)
cols = ["comparacao", "n", "det", "modelo", "mediana_dif", "seq_favoraveis_a", "p_wilcoxon", "p_holm_12", "p_holm_24", "p_nb", "p_nb_holm_12", "p_nb_holm_24"]
print("\nE4 validação"); print(val[cols].round(4).to_string(index=False))
val[cols].to_csv("/home/claude/expl/saida/e4_validacao.csv", index=False)
# teste: só recalcular o Holm de 24 com os p já relatados (sem treinar nem avaliar nada)
te = pd.read_csv(comum.B + "/05_Codigo_Rev00/analise_artigo/teste_reservado/analise/tabela_pareada_teste.csv")
te = te[te.tipo == "principal"].copy()
assert len(te) == 24
te["p_holm_24"] = holm(te.p_wilcoxon)
print("\nE4 teste (Holm de 24 sobre os p já relatados)"); print(te[["comparacao", "n", "det", "modelo", "mediana_dif", "p_wilcoxon", "p_holm", "p_holm_24"]].round(4).to_string(index=False))
te.to_csv("/home/claude/expl/saida/e4_teste_holm24.csv", index=False)
