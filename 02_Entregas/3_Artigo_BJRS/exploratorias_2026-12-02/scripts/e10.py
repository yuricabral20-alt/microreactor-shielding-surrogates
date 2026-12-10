"""E10: linha de base física na validação. Regressão log-linear de atenuação (mínimos quadrados) com intercepto por ordem.
A (principal): log10 H = a_ordem + b_c t_c + b_a t_a + b_p t_p, com as 3 espessuras da direção do detector.
B (sensibilidade): o mesmo com as 6 espessuras.
Ordem ausente no treino: intercepto = média dos interceptos estimados. Mesmas divisões da validação congelada."""
import sys; sys.path.insert(0, "/home/claude/expl/scripts")
import numpy as np, pandas as pd
import comum
b = comum.base_desenv(); seqs = comum.sequencias()
o = b.ordem.to_numpy().astype(int)
T = {"det_r": b[["t_c_r", "t_a_r", "t_p_r"]].to_numpy(), "det_e": b[["t_c_e", "t_a_e", "t_p_e"]].to_numpy()}
T6 = b[comum.COLS_T].to_numpy()
def ajusta_prevê(t, tr, ev, y):
    pres = np.unique(o[tr])
    D = np.hstack([(o[tr][:, None] == pres[None, :]).astype(float), t[tr]])
    coef, *_ = np.linalg.lstsq(D, y[tr], rcond=None)
    a = dict(zip(pres, coef[:len(pres)])); am = np.mean(coef[:len(pres)])
    return np.array([a.get(k, am) for k in o[ev]]) + t[ev] @ coef[len(pres):], len(pres), coef[len(pres):]
lin = []; inclin = []
for n, s, tr, ev in comum.divisoes(b, seqs):
    for d in ("det_r", "det_e"):
        y = b[f"y_{d}"].to_numpy()
        for nome, t in (("A_3esp", T[d]), ("B_6esp", T6)):
            p, nord, sl = ajusta_prevê(t, tr, ev, y)
            lin.append(dict(n=n, seq=s + 1, det=d, modelo="base_loglin", repr=nome, rmse=float(np.sqrt(np.mean((p - y[ev]) ** 2))), ordens_no_treino=nord))
            if nome == "A_3esp": inclin.append(dict(n=n, det=d, **{f"b_{m}": v for m, v in zip("cap", sl)}))
e10 = pd.DataFrame(lin); e10.to_csv("/home/claude/expl/saida/e10_base_loglin.csv", index=False)
val = pd.read_csv(comum.VAL); val = val[val.repr.isin(["bruta", "controle", "fisica"])]
print("Mediana do RMSE (log10) na validação, 10 sequências")
med = pd.concat([val, e10]).groupby(["det", "n", "modelo", "repr"]).rmse.median().unstack(["modelo", "repr"])
print(med.round(3).to_string())
print("\nSequências (de 10) em que o modelo bate a base A_3esp:")
bA = e10[e10.repr == "A_3esp"].set_index(["n", "seq", "det"]).rmse
out = []
for (m, r), g in val.groupby(["modelo", "repr"]):
    g = g.set_index(["n", "seq", "det"]).rmse
    for (n, d), gg in g.groupby(level=["n", "det"]):
        dif = gg - bA.loc[gg.index]
        out.append(dict(det=d, n=n, modelo=m, repr=r, vence=int((dif < 0).sum()), mediana_dif=float(dif.median())))
print(pd.DataFrame(out).pivot_table(index=["det", "n"], columns=["modelo", "repr"], values="vence").to_string())
print("\nOrdens presentes no treino (mín por n):", e10.groupby("n").ordens_no_treino.min().to_dict())
i = pd.DataFrame(inclin); i["TVL_c"] = -1 / i.b_c; i["TVL_a"] = -1 / i.b_a; i["TVL_p"] = -1 / i.b_p
print("\nInclinações da base A (mediana, log10 por cm) e espessura equivalente a fator 10 (cm):")
print(i.groupby(["det", "n"]).median().round(3).to_string())
