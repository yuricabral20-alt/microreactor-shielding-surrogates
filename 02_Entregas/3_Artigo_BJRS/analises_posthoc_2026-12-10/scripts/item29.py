import os, sys, numpy as np, pandas as pd
COD = os.path.expanduser("~/an/cod"); sys.path.insert(0, COD)
from rev00 import atributos, geometria, config
OM = os.path.expanduser("~/an/openmc/trabalho")
doe = pd.read_csv(f"{COD}/doe/doe_rev00.csv"); ref = pd.read_csv(f"{OM}/rev00/campanha/hstar10_refinado_poster_2026-11-15.csv")
nome = dict(zip(doe.ordem, doe.ordem_nome)); b = doe.merge(ref, on="id")
ok = np.isfinite(b[["det_r_log10_Hstar", "det_e_log10_Hstar", "det_r_dp_log10_Hstar", "det_e_dp_log10_Hstar"]]).all(axis=1)
dev = b[ok & (b.conjunto == "desenv")].reset_index(drop=True)
conf = pd.read_csv(f"{COD}/analise_artigo/confirmacoes_18.csv")
T = list(geometria.COLUNAS_T)
nz = lambda t: (np.asarray(t, float) - config.ESPESSURA_MIN_CM) / (config.ESPESSURA_MAX_CM - config.ESPESSURA_MIN_CM)
Xd, od = nz(dev[T]), dev.ordem.to_numpy()
# distância LOO entre configurações de desenvolvimento da mesma ordem
loo = []
for i in range(len(dev)):
    k = (od == od[i]); k[i] = False
    loo.append(np.sqrt(((Xd[k] - Xd[i]) ** 2).sum(1)).min())
loo = np.array(loo)
print("dev, NN mesma ordem (espessuras normalizadas, 6D): mediana %.3f, p90 %.3f, máx %.3f" % (np.median(loo), np.percentile(loo, 90), loo.max()))
for o in sorted(set(od)): print(f"  {nome[o]}: mediana {np.median(loo[od==o]):.3f} (n={(od==o).sum()})")
feas = (dev.det_r_total_mSv_h_Hstar <= 0.1) & (dev.det_e_total_mSv_h_Hstar <= 0.1)
print("\nDesenvolvimento com rótulo factível nos dois detectores:", int(feas.sum()), "de", len(dev))
print(dev[feas].groupby("ordem_nome").agg(n=("id", "size"), massa_min=("massa_t", "min")).to_string())
pac = dev[dev.ordem_nome == nome[5]]
print(f"\nOrdem {nome[5]} (P-S-C): {len(pac)} no desenvolvimento, factíveis {int(feas[dev.ordem_nome == nome[5]].sum())}, massa mín. do desenvolvimento {pac.massa_t.min():.0f} t, mín. factível {pac[feas[pac.index]].massa_t.min() if feas[pac.index].any() else float('nan'):.0f} t")
lin = []
for _, r in conf.iterrows():
    x = nz(r[T].to_numpy()); k = od == r.ordem
    dd = np.sqrt(((Xd[k] - x) ** 2).sum(1)); j = np.argsort(dd)[:3]
    vizinhos = dev[k].iloc[j]
    pct = (loo[od == r.ordem] < dd.min()).mean() * 100
    lin.append(dict(id=r.id, repr=r.repr, k=r.k_sigma, ordem=nome[r.ordem], massa_t=round(r.massa_t), nn_dist=dd.min(), pct_vs_loo=pct,
                    viz_ids=list(vizinhos.id), viz_massa=list(vizinhos.massa_t.round()), viz_r=list(vizinhos.det_r_total_mSv_h_Hstar.round(3)), viz_e=list(vizinhos.det_e_total_mSv_h_Hstar.round(3)),
                    t_c_r=round(r.t_c_r, 1)))
L = pd.DataFrame(lin); pd.set_option("display.width", 250); print(L.to_string(index=False))
L.to_csv(os.path.expanduser("~/an/saida/item29_distancia.csv"), index=False)
print("\nfração dos 18 cujo NN fica acima do p90 LOO da ordem:", (L.pct_vs_loo >= 90).mean())
# massa: projetos abaixo da massa mínima do desenvolvimento P-S-C?
print("massa dos 18: %d a %d t | menor massa P-S-C no desenvolvimento %d t | menor massa geral no desenvolvimento %d t" % (conf.massa_t.min(), conf.massa_t.max(), pac.massa_t.min(), dev.massa_t.min()))
print("P-S-C no desenvolvimento com t_c_r < 30 cm:", int((pac.t_c_r < 30).sum()))
