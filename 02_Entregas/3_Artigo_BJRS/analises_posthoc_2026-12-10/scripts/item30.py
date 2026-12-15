"""Item 30: o CatBoost (todas as 183 de desenvolvimento) também consideraria factíveis os 18 projetos?
Confere também o GP (semente 0, como em aprender.py otimizar) contra mu gravado."""
import os, sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
COD = os.path.expanduser("~/an/cod"); sys.path.insert(0, COD)
from rev00 import atributos, experimento, geometria
from rev00.modelos import CatBoostDose, GPDose
base = experimento.carregar_base(f"{COD}/doe/doe_rev00.csv",
    os.path.expanduser("~/an/openmc/trabalho/rev00/campanha/hstar10_refinado_poster_2026-11-15.csv"), "Hstar")
coef = atributos.carregar_coeficientes(f"{COD}/rev00/coeficientes.json")
dev = base[base.conjunto == "desenv"]
C = pd.read_csv(f"{COD}/analise_artigo/confirmacoes_18.csv")
F = pd.read_csv("/mnt/project-files/confirmacoes/tabela_final_confirmacoes_2026-12-07.csv")
cols = list(geometria.COLUNAS_T)
lin = []
for r in ("bruta", "controle", "fisica"):
    Xd = atributos.representacao(dev[cols].values, dev.ordem.values, r, coef if r == "fisica" else None)
    Xc = atributos.representacao(C[cols].values, C.ordem.values, r, coef if r == "fisica" else None)
    for d in ("det_r", "det_e"):
        y, sy = dev[f"y_{d}"].values, dev[f"sy_{d}"].values
        cb = CatBoostDose(semente=1200).fit(Xd, dev.ordem.values, y, sy)
        gp = GPDose(semente=0).fit(Xd, dev.ordem.values, y, sy)
        mcb = cb.predict(Xc, C.ordem.values); mgp, sgp = gp.predict(Xc, C.ordem.values, return_std=True)
        for k, i in enumerate(C.id):
            lin.append({"id": i, "repr_modelo": r, "det": d, "cb_mu": mcb[k], "gp_mu": mgp[k], "gp_sd": sgp[k]})
P = pd.DataFrame(lin)
# só a previsão da representação que gerou cada projeto
P = P.merge(C[["id", "repr", "k_sigma", "mu_det_r", "mu_det_e", "massa_t"]], on="id")
P = P[P.repr_modelo == P.repr]
w = P.pivot_table(index=["id", "repr", "k_sigma", "massa_t"], columns="det", values=["cb_mu", "gp_mu", "gp_sd"]).reset_index()
w.columns = ["_".join([c for c in x if c]) for x in w.columns]
w = w.merge(C[["id", "mu_det_r", "mu_det_e"]], on="id").merge(F[["id", "Hstar_r_mSv_h", "Hstar_e_mSv_h"]], on="id")
w["openmc_r"] = np.log10(w.Hstar_r_mSv_h); w["openmc_e"] = np.log10(w.Hstar_e_mSv_h)
w["cb_factivel"] = (w.cb_mu_det_r <= -1) & (w.cb_mu_det_e <= -1)
w["gp_check_r"] = w.gp_mu_det_r - w.mu_det_r
w.to_csv(os.path.expanduser("~/an/saida/item30_catboost_18.csv"), index=False)
pd.set_option("display.width", 250)
print(w[["id", "repr", "k_sigma", "massa_t", "mu_det_r", "gp_check_r", "cb_mu_det_r", "openmc_r", "mu_det_e", "cb_mu_det_e", "openmc_e", "cb_factivel"]].round(3).to_string(index=False))
print("CatBoost factíveis (média <= -1 nos dois):", int(w.cb_factivel.sum()), "de", len(w))
