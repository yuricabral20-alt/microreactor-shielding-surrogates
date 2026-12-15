"""Item 10 (post hoc): SHAP nativo do CatBoost (get_feature_importance type='ShapValues'), n = 183, semente 1200
(a mesma do teste pré-especificado com todo o desenvolvimento), três representações, dois detectores.
Média de |SHAP| por atributo no conjunto de teste (68 casos) e no treino. Leitura descritiva, sem causalidade.
Uso: python shap_catboost.py <saida.csv>"""
import os, sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
COD = os.path.expanduser("~/an/cod"); sys.path.insert(0, COD)
from rev00 import atributos, experimento, geometria
from rev00.modelos import CatBoostDose
from catboost import Pool
base = experimento.carregar_base(f"{COD}/doe/doe_rev00.csv",
    os.path.expanduser("~/an/openmc/trabalho/rev00/campanha/hstar10_refinado_poster_2026-11-15.csv"), "Hstar")
coef = atributos.carregar_coeficientes(f"{COD}/rev00/coeficientes.json")
C = list(geometria.COLUNAS_T); out = []
for conj in ("desenv", "teste"):
    pass
seq1 = pd.read_csv(f"{COD}/doe/sequencias.csv").drop(columns="sequencia").to_numpy()[0]
pos = {int(i): k for k, i in enumerate(base["id"].to_numpy())}
dev = base.iloc[[pos[int(i)] for i in seq1 if int(i) in pos]]  # mesma ordem do laço pré-especificado (folds do KFold)
assert (dev.conjunto == "desenv").all() and len(dev) == (base.conjunto == "desenv").sum()
te = base[base.conjunto == "teste"]
for r in ("fisica", "controle", "bruta"):
    nomes = list(atributos.NOMES[r]) + ["ordem"]
    Xd = atributos.representacao(dev[C].to_numpy(), dev.ordem.to_numpy(), r, coef if r == "fisica" else None)
    Xt = atributos.representacao(te[C].to_numpy(), te.ordem.to_numpy(), r, coef if r == "fisica" else None)
    for d in ("det_r", "det_e"):
        ok = dev[f"y_{d}"].notna().to_numpy(); okt = te[f"y_{d}"].notna().to_numpy()
        m = CatBoostDose(semente=1200).fit(Xd[ok], dev.ordem.to_numpy()[ok], dev[f"y_{d}"].to_numpy()[ok])
        for nome_conj, X, o in (("treino", Xd[ok], dev.ordem.to_numpy()[ok]), ("teste", Xt[okt], te.ordem.to_numpy()[okt])):
            df = m._quadro(X, o)
            sv = m.cb.get_feature_importance(Pool(df, cat_features=[df.columns.get_loc("ordem")]), type="ShapValues")[:, :-1]
            imp = np.abs(sv).mean(0)
            for k, nm in enumerate(nomes):
                out.append({"repr": r, "det": d, "conjunto": nome_conj, "atributo": nm, "mean_abs_shap": imp[k], "hp": str(m.hp)})
        print(r, d, m.hp, flush=True)
O = pd.DataFrame(out); O.to_csv(sys.argv[1], index=False)
for (r, d), g in O[O.conjunto == "teste"].groupby(["repr", "det"]):
    print(r, d, g.sort_values("mean_abs_shap", ascending=False).head(6)[["atributo", "mean_abs_shap"]].round(3).values.tolist())
