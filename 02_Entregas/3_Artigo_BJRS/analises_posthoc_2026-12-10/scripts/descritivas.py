"""Itens 17, 19, 20, 21 e 29 do professor (descritivos, sem novo uso de modelo no teste)."""
import os, sys, glob, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
COD = os.path.expanduser("~/an/cod"); sys.path.insert(0, COD)
from rev00 import atributos, geometria
OM = os.path.expanduser("~/an/openmc/trabalho")
doe = pd.read_csv(f"{COD}/doe/doe_rev00.csv")
ref = pd.read_csv(f"{OM}/rev00/campanha/hstar10_refinado_poster_2026-11-15.csv")
c9 = pd.read_csv(f"{OM}/rev00/campanha/hstar10_campanha_2026-11-14.csv")
nome = dict(zip(doe.ordem, doe.ordem_nome))
b = doe.merge(ref, on="id", how="left")
for d in ("det_r", "det_e"): b[f"ok_{d}"] = np.isfinite(b[f"{d}_log10_Hstar"]) & np.isfinite(b[f"{d}_dp_log10_Hstar"])
b["ok"] = b.ok_det_r & b.ok_det_e
out = []
def P(s): out.append(str(s))
# 17
P("== 17. RSD (H*(10)) dos rótulos usados (base refinada, 183 dev + 68 teste com dose nos dois)")
bo = b[b.ok]
q = lambda s: f"média {s.mean()*100:.1f} | mediana {s.median()*100:.1f} | Q1 {s.quantile(.25)*100:.1f} | Q3 {s.quantile(.75)*100:.1f} | máx {s.max()*100:.1f} | mín {s.min()*100:.1f} (n={len(s)})"
for d in ("det_r", "det_e"):
    P(f"-- {d} geral: " + q(bo[f"{d}_rsd_Hstar"]))
    for cj, g in bo.groupby("conjunto"): P(f"   {cj}: " + q(g[f"{d}_rsd_Hstar"]))
    for o, g in bo.groupby("ordem_nome"): P(f"   {o}: " + q(g[f"{d}_rsd_Hstar"]))
    P(f"   fração com RSD > 50 %: {(bo[f'{d}_rsd_Hstar']>0.5).mean()*100:.1f} % | > 20 %: {(bo[f'{d}_rsd_Hstar']>0.2).mean()*100:.1f} % | <= 10 %: {(bo[f'{d}_rsd_Hstar']<=0.1).mean()*100:.1f} %")
tab17 = []
for d in ("det_r", "det_e"):
    for (cj, o), g in bo.groupby(["conjunto", "ordem_nome"]):
        s = g[f"{d}_rsd_Hstar"]; tab17.append(dict(det=d, conjunto=cj, ordem=o, n=len(s), media=s.mean(), mediana=s.median(), q1=s.quantile(.25), q3=s.quantile(.75), max=s.max()))
pd.DataFrame(tab17).to_csv(os.path.expanduser("~/an/saida/item17_rsd.csv"), index=False)
# 20
P("\n== 20. Exclusões (sem dose em algum detector)")
ex = b[~b.ok]
P(f"total {len(ex)}: " + ", ".join(f"{k} {v}" for k, v in ex.conjunto.value_counts().items()))
P(ex.groupby(["conjunto", "ordem_nome"]).size().to_string())
P("detector sem dose: só radial %d, só axial %d, ambos %d" % (((~ex.ok_det_r)&ex.ok_det_e).sum(), (ex.ok_det_r&~ex.ok_det_e).sum(), ((~ex.ok_det_r)&(~ex.ok_det_e)).sum()))
P("T_r das excluídas: mín %.1f, mediana %.1f, máx %.1f cm | T_r das incluídas: mediana %.1f, máx %.1f" % (ex.T_r.min(), ex.T_r.median(), ex.T_r.max(), bo.T_r.median(), bo.T_r.max()))
P("T_e das excluídas: mín %.1f, mediana %.1f, máx %.1f cm" % (ex.T_e.min(), ex.T_e.median(), ex.T_e.max()))
P("contagem por ordem no DOE e excluídas: \n" + pd.concat([doe.groupby('ordem_nome').size().rename('doe'), ex.groupby('ordem_nome').size().rename('excl')], axis=1).fillna(0).astype(int).to_string())
ex[["id", "conjunto", "ordem_nome", "T_r", "T_e", "massa_t", "ok_det_r", "ok_det_e"]].to_csv(os.path.expanduser("~/an/saida/item20_exclusoes.csv"), index=False)
# 19
P("\n== 19. Refinamento (50 casos): 900 s x estendido")
m = c9.merge(ref, on="id", suffixes=("_900", "_ref"))
mud = m[(m.det_r_rsd_Hstar_900.fillna(-1) != m.det_r_rsd_Hstar_ref.fillna(-1)) | (m.det_e_rsd_Hstar_900.fillna(-1) != m.det_e_rsd_Hstar_ref.fillna(-1))]
P(f"casos com rótulo alterado pelo refinamento: {len(mud)} | conjuntos: {doe.set_index('id').loc[mud.id,'conjunto'].value_counts().to_dict()}")
rows = []
for d in ("det_r", "det_e"):
    a, c = mud[f"{d}_log10_Hstar_900"], mud[f"{d}_log10_Hstar_ref"]; k = np.isfinite(a) & np.isfinite(c)
    dif = (c - a)[k]
    r9, rr = mud[f"{d}_rsd_Hstar_900"][k], mud[f"{d}_rsd_Hstar_ref"][k]
    P(f"-- {d}: n={k.sum()} | Δlog10 (estendido − 900 s): mediana {dif.median():+.3f}, média {dif.mean():+.3f}, Q1 {dif.quantile(.25):+.3f}, Q3 {dif.quantile(.75):+.3f}, mín {dif.min():+.3f}, máx {dif.max():+.3f} | sobe em {(dif>0).sum()}/{k.sum()}")
    P(f"   RSD mediano 900 s {r9.median()*100:.1f} % -> estendido {rr.median()*100:.1f} % | |Δ| > 2σ_900: {(np.abs(dif) > 2*mud[f'{d}_dp_log10_Hstar_900'][k]).sum()}")
    P(f"   ganhou escore no refinamento: {(~np.isfinite(a) & np.isfinite(c)).sum()}")
mud[["id"]].assign(ordem=doe.set_index('id').loc[mud.id,'ordem_nome'].values).to_csv(os.path.expanduser("~/an/saida/item19_refinados.csv"), index=False)
# 21
P("\n== 21. id 54: valores individuais das rodadas (E11 + campanha)")
for f in sorted(glob.glob(f"{OM}/e11_replicas/*054*/hstar10.csv")):
    r = pd.read_csv(f).iloc[0]
    P(f"{os.path.basename(os.path.dirname(f))}: radial {r.det_r_total_mSv_h_Hstar:.4g} mSv/h (RSD {r.det_r_rsd_Hstar*100:.0f} %) | axial {r.det_e_total_mSv_h_Hstar:.4g} (RSD {r.det_e_rsd_Hstar*100:.0f} %)")
r = ref[ref.id == 54].iloc[0]; r9 = c9[c9.id == 54].iloc[0]
P(f"campanha 900 s: radial {r9.det_r_total_mSv_h_Hstar:.4g} (RSD {r9.det_r_rsd_Hstar*100:.0f} %) | axial {r9.det_e_total_mSv_h_Hstar:.4g} (RSD {r9.det_e_rsd_Hstar*100:.0f} %)")
P(f"rótulo usado (refinado): radial {r.det_r_total_mSv_h_Hstar:.4g} (RSD {r.det_r_rsd_Hstar*100:.0f} %) | axial {r.det_e_total_mSv_h_Hstar:.4g}")
open(os.path.expanduser("~/an/saida/descritivas.txt"), "w").write("\n".join(out)); print("\n".join(out))
