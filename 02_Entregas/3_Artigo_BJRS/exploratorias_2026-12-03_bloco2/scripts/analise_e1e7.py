"""Resumo da E1 e da E7 (só lê as saídas de e1.py e e7.py e os arquivos congelados)."""
import glob, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import comum
from rev00.estatistica import comparacoes_pareadas, holm
from pymoo.indicators.hv import HV
pd.set_option("display.width", 220)
U = comum.B + "/05_Codigo_Rev00/analise_artigo"
# ---------------- E1 ----------------
e1 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("e1_metricas_det_*.csv"))])
val = pd.read_csv(comum.VAL)
cb = val[(val.modelo == "catboost") & val.repr.isin(["controle", "fisica"])][["n", "seq", "det", "modelo", "repr", "n_atributos", "rmse", "mae", "r2"]]
df = pd.concat([e1, cb], ignore_index=True)
med = df.groupby(["det", "n", "modelo", "repr"]).rmse.median().unstack("repr")[["controle", "fisica", "fisica_perm1", "fisica_perm2", "fisica_vol"]]
print("E1. Mediana do RMSE (log10) na validação, 10 sequências"); print(med.round(3).to_string())
med.to_csv("e1_medianas.csv")
linhas = []
for a, b in (("fisica", "controle"), ("fisica_perm1", "fisica"), ("fisica_perm2", "fisica"), ("fisica_vol", "fisica"),
             ("fisica_perm1", "controle"), ("fisica_perm2", "controle"), ("fisica_vol", "controle")):
    c = comparacoes_pareadas(df, a, b); linhas.append(c)
comp = pd.concat(linhas, ignore_index=True)
comp.to_csv("e1_comparacoes.csv", index=False)
cols = ["comparacao", "n", "det", "modelo", "mediana_dif", "seq_favoraveis_a", "p_wilcoxon", "p_holm"]
print("\nE1. Diferenças pareadas (a − b; negativo favorece a). Holm dentro de cada comparação (família de 12)")
print(comp[cols].round(4).to_string(index=False))
# ---------------- E7 ----------------
def fact(f): return f[(f.g_det_r <= 0) & (f.g_det_e <= 0)]
cong = {(r, p): pd.read_csv(f"{U}/{p}/frente_{r}.csv") for r in ("fisica", "controle", "bruta") for p in ("otim_k1645_g150", "otim_k1645_g200", "otim_k0_g200")}
todas = pd.concat([fact(cong[(r, p)]) for r in ("fisica", "controle", "bruta") for p in ("otim_k1645_g150", "otim_k1645_g200")])
ref = 1.1 * todas[["massa_t", "volume_m3"]].max().to_numpy(); hv = HV(ref_point=ref)
print("\nE7. Ponto de referência (t, m3):", np.round(ref, 1))
print("Conferência: HV das frentes congeladas k=1,645, 200 ger.:", {r: round(float(hv(fact(cong[(r, 'otim_k1645_g200')])[['massa_t', 'volume_m3']].to_numpy())), 1) for r in ("fisica", "controle", "bruta")})
res = []
for fn in sorted(glob.glob("e7_frente_*.csv")):
    f = pd.read_csv(fn); ff = fact(f); r = f.repr.iloc[0]; k = float(f.k_sigma.iloc[0]); s = int(f.semente.iloc[0])
    mv = ff.sort_values("volume_m3").iloc[0] if len(ff) else None
    res.append(dict(repr=r, k=k, semente=s, n_frente=len(f), n_fact=len(ff), hv=float(hv(ff[["massa_t", "volume_m3"]].to_numpy())) if len(ff) else 0.0,
                    massa_min=ff.massa_t.min(), massa_max=ff.massa_t.max(), vol_min=ff.volume_m3.min(), vol_max=ff.volume_m3.max(),
                    ordens=",".join(sorted({str(int(x)) for x in ff.ordem})),
                    Tr_menor_vol=(mv.t_c_r + mv.t_a_r + mv.t_p_r) if mv is not None else np.nan, Te_menor_vol=(mv.t_c_e + mv.t_a_e + mv.t_p_e) if mv is not None else np.nan))
e7 = pd.DataFrame(res).sort_values(["repr", "k", "semente"]); e7.to_csv("e7_resumo.csv", index=False)
print(e7.round(1).to_string(index=False))
print("\nConferência da semente 1 contra a frente congelada (mesma semente):")
for r in ("fisica", "controle", "bruta"):
    for k, p in ((1.645, "otim_k1645_g200"), (0.0, "otim_k0_g200")):
        fc = fact(cong[(r, p)]); s1 = e7[(e7.repr == r) & (e7.k == k) & (e7.semente == 1)].iloc[0]
        print(f"  {r} k={k:g}: congelada {len(fc)} factíveis, HV {float(hv(fc[['massa_t','volume_m3']].to_numpy())):.1f}, massa mín {fc.massa_t.min():.1f} | semente 1 aqui: {int(s1.n_fact)}, HV {s1.hv:.1f}, massa mín {s1.massa_min:.1f}")
print("\nDispersão entre as 5 sementes:")
g = e7.groupby(["repr", "k"]).agg(hv_min=("hv", "min"), hv_max=("hv", "max"), hv_cv=("hv", lambda x: x.std() / x.mean()), massa_min_min=("massa_min", "min"), massa_min_max=("massa_min", "max"),
                                    vol_min_min=("vol_min", "min"), vol_min_max=("vol_min", "max"), ordens=("ordens", lambda x: " | ".join(sorted(set(x)))))
print(g.round(3).to_string())
