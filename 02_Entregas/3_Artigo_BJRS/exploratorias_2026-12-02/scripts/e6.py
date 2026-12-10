"""E6: comparação descritiva desenvolvimento x teste (T_r, T_e, ordem, RSD) e taxa de exclusão por ordem e faixa de T_r. Sem modelo e sem ler nenhuma dose."""
import sys; sys.path.insert(0, "/home/claude/expl/scripts")
import numpy as np, pandas as pd
from scipy import stats
import comum
doe = pd.read_csv(comum.DOE)
h = pd.read_csv(comum.RES)[["id", "det_r_rsd_Hstar", "det_e_rsd_Hstar", "det_r_log10_Hstar", "det_e_log10_Hstar"]]
# só a existência de dose (finito ou não) é usada; o valor da dose é descartado logo abaixo
h["tem_dose"] = np.isfinite(h[["det_r_log10_Hstar", "det_e_log10_Hstar"]]).all(axis=1)
h = h.drop(columns=["det_r_log10_Hstar", "det_e_log10_Hstar"])
d = doe.merge(h, on="id", how="left")
d["tem_dose"] = d["tem_dose"].fillna(False).astype(bool)
assert (d.groupby("conjunto").size().to_dict() == {"desenv": 200, "teste": 80})
print("Com dose:", d[d.tem_dose].groupby("conjunto").size().to_dict(), "| sem dose:", d[~d.tem_dose].groupby("conjunto").size().to_dict())
ok = d[d.tem_dose]
dv, te = ok[ok.conjunto == "desenv"], ok[ok.conjunto == "teste"]
def q(x): return f"{np.percentile(x,10):.0f} / {np.median(x):.0f} / {np.percentile(x,90):.0f}"
def qp(x): return f"{np.percentile(x,10):.0%} / {np.median(x):.0%} / {np.percentile(x,90):.0%}"
print("\nVariável | desenv (P10/P50/P90) | teste (P10/P50/P90) | KS p (descritivo)")
for v, f in (("T_r", q), ("T_e", q), ("massa_t", q), ("det_r_rsd_Hstar", qp), ("det_e_rsd_Hstar", qp)):
    print(f"{v} | {f(dv[v])} | {f(te[v])} | {stats.ks_2samp(dv[v], te[v]).pvalue:.2f}")
ct = pd.crosstab(ok.ordem_nome, ok.conjunto)
print("\nOrdem (com dose):"); print(ct.to_string()); print("qui-quadrado p =", round(stats.chi2_contingency(ct)[1], 2))
for c in ("desenv", "teste"):
    x = ok[ok.conjunto == c]
    print(f"{c}: RSD > 30 % em algum detector: {np.mean((x.det_r_rsd_Hstar > .3) | (x.det_e_rsd_Hstar > .3)):.0%}; RSD > 50 %: {np.mean((x.det_r_rsd_Hstar > .5) | (x.det_e_rsd_Hstar > .5)):.0%}")
# exclusão por ordem e faixa de T_r (tercis dos 280)
cortes = np.percentile(d.T_r, [100 / 3, 200 / 3])
d["faixa_T_r"] = pd.cut(d.T_r, [-np.inf, *cortes, np.inf], labels=[f"T_r < {cortes[0]:.0f}", f"{cortes[0]:.0f} a {cortes[1]:.0f}", f"T_r > {cortes[1]:.0f}"])
print("\nTaxa de exclusão (sem dose) por ordem:"); print(d.assign(excl=~d.tem_dose).pivot_table(index="ordem_nome", columns="conjunto", values="excl", aggfunc=["sum", "count"]).to_string())
print("\nTaxa de exclusão por faixa de T_r:"); print(d.assign(excl=~d.tem_dose).pivot_table(index="faixa_T_r", columns="conjunto", values="excl", aggfunc=["sum", "count"], observed=False).to_string())
print("\nExcluídas: T_r e T_e (P10/P50/P90):", q(d[~d.tem_dose].T_r), "|", q(d[~d.tem_dose].T_e), "| com dose:", q(ok.T_r), "|", q(ok.T_e))
