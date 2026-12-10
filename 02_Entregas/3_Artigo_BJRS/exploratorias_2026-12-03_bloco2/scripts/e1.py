"""E1: placebos dependentes da ordem, na validação. Definições fixadas antes de rodar (03/12/2026, cerca de 20h50):
 controle e fisica: representações congeladas (15 colunas), recalculadas nesta máquina para o pareamento
 fisica_perm1: a coluna de massa usa densidades em permutação cíclica (concreto recebe a do aço, aço a do PEB, PEB a do concreto)
 fisica_perm2: a outra permutação sem ponto fixo (concreto recebe a do PEB, aço a do concreto, PEB a do aço)
 fisica_vol: a coluna de massa é trocada pelos volumes de concreto, aço e PEB (m3), sem densidade (17 colunas)
GP e CatBoost congelados, mesmas sementes (1000(s+1)+n) e divisões da validação congelada, n = 25, 50 e 100.
CatBoost: só os três placebos são treinados aqui. Física e controle vêm do CSV congelado, que esta máquina reproduz exatamente
(conferido em 4 casos, diferença zero). GP: as 5 representações treinadas aqui, porque o GP congelado varia até 0,07 entre máquinas.
Uso: python e1.py det_r|det_e"""
import sys, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import comum
from rev00 import atributos, geometria, config
from rev00.modelos import GPDose, CatBoostDose, metricas
det = sys.argv[1]
b = comum.base_desenv(); seqs = comum.sequencias()
coef = atributos.carregar_coeficientes(atributos.ARQ_COEFICIENTES)
t = b[comum.COLS_T].to_numpy(); o = b.ordem.to_numpy()
rho = config.DENSIDADES_G_CM3
perm1 = {"c": rho["a"], "a": rho["p"], "p": rho["c"]}
perm2 = {"c": rho["p"], "a": rho["c"], "p": rho["a"]}
Xf = atributos.representacao(t, o, "fisica", coef)
im = atributos.NOMES["fisica"].index("massa_t")
assert np.allclose(Xf[:, im], geometria.massa_t(t, o))
def troca_massa(dens):
    X = Xf.copy(); X[:, im] = geometria.massa_t(t, o, densidades=dens); return X
vol = geometria.volumes_camadas_cm3(t, o); _, _, mats = geometria.espessuras_por_camada(t, o)
Vm = np.column_stack([(vol * (mats == m)).sum(axis=1) for m in "cap"]) / 1e6
X = {"controle": atributos.representacao(t, o, "controle"), "fisica": Xf,
     "fisica_perm1": troca_massa(perm1), "fisica_perm2": troca_massa(perm2),
     "fisica_vol": np.hstack([np.delete(Xf, im, axis=1), Vm])}
if det == "det_r":
    from scipy.stats import spearmanr
    for k in ("fisica_perm1", "fisica_perm2"):
        print(f"Spearman(massa verdadeira, {k}) = {spearmanr(Xf[:, im], X[k][:, im]).correlation:.3f}")
    print("dimensões:", {k: v.shape[1] for k, v in X.items()}, flush=True)
y = b[f"y_{det}"].to_numpy(); sy = b[f"sy_{det}"].to_numpy()
lin = []; t0 = time.time()
for n, s, tr, ev in comum.divisoes(b, seqs):
    sem = 1000 * (s + 1) + n
    for nm in ("gp", "catboost"):
        for r, Xr in X.items():
            if nm == "catboost" and r in ("controle", "fisica"): continue
            mod = (GPDose(semente=sem) if nm == "gp" else CatBoostDose(semente=sem)).fit(Xr[tr], o[tr], y[tr], sy[tr])
            lin.append({"n": n, "seq": s + 1, "det": det, "modelo": nm, "repr": r, "n_atributos": Xr.shape[1], **metricas(y[ev], mod.predict(Xr[ev], o[ev]))})
    print(f"{det} n={n} seq={s+1} ok, {time.time()-t0:.0f} s", flush=True)
pd.DataFrame(lin).to_csv(f"e1_metricas_{det}.csv", index=False)
print("FIM", flush=True)
