# Lote 23 (15/12/2026): Tabela S8, um projeto por linha (item 2 do parecer final do professor).
# Entradas (repositório microreactor-shielding-surrogates, commit fba8374):
#   05_Codigo_Rev00/analise_artigo/confirmacoes_18.csv  (espessuras, massa, volume, mu e sigma do GP)
#   03_OpenMC/trabalho/rev00/confirmacao/hstar10_confirmacao.csv  (H*(10) recalculado e RSD)
# Uso: python3 tab_s8.py <raiz do repositório> <saida.json>
import sys, json, math, pandas as pd
R, out = sys.argv[1], sys.argv[2]
c = pd.read_csv(f"{R}/05_Codigo_Rev00/analise_artigo/confirmacoes_18.csv")
h = pd.read_csv(f"{R}/03_OpenMC/trabalho/rev00/confirmacao/hstar10_confirmacao.csv")
d = c.merge(h, on="id").sort_values("id")
assert len(d) == 18 and (d.ordem == 5).all()
REP = {"bruta": "Raw", "controle": "Control", "fisica": "Physics"}
POS = {"menor_volume": "smallest", "central": "central", "maior_volume": "largest"}
f = lambda x, n=2: f"{x:.{n}f}".replace("-", "−")
def g(x): return f"{x:.2f}" if x < 10 else f"{x:.1f}"
rows = [["Design", "Representation, k, front position", "Layers P / S / C, radial (cm)", "Layers P / S / C, axial (cm)", "Mass (t)", "Volume (m^{3})",
         "Radial Ḣ\\*(10) (mSv/h)", "RSD (%)", "Factor", "μ ± σ", "z", "Axial Ḣ\\*(10) (mSv/h)", "RSD (%)", "Factor", "μ ± σ", "z", "Within 2σ_{MC} of the target"]]
res = []
for _, r in d.iterrows():
    cel = [str(int(r.id)), f"{REP[r['repr']]}, {r.k_sigma:g}, {POS[r.posicao]}",
           f"{r.t_p_r:.1f} / {r.t_a_r:.1f} / {r.t_c_r:.1f}", f"{r.t_p_e:.1f} / {r.t_a_e:.1f} / {r.t_c_e:.1f}", f"{r.massa_t:.0f}", f"{r.volume_m3:.0f}"]
    amb = []
    for dt, nome in (("det_r", "radial"), ("det_e", "axial")):
        y = r[f"{dt}_log10_Hstar"]; rsd = r[f"{dt}_rsd_Hstar"]; H = r[f"{dt}_total_mSv_h_Hstar"]
        smc = rsd / math.log(10); assert abs(smc - r[f"{dt}_dp_log10_Hstar"]) < 1e-9 and abs(math.log10(H) - y) < 1e-9
        mu, sg = r[f"mu_{dt}"], r[f"sigma_{dt}"]
        z = (y - mu) / math.sqrt(sg**2 + smc**2); fator = H / 0.1
        dentro = abs(y + 1) < 2 * smc
        assert y > -1  # todas as estimativas pontuais acima da meta
        if dentro: amb.append(nome)
        cel += [g(H), f"{100*rsd:.0f}", (f"{fator:.1f}" if fator < 10 else f"{fator:.0f}"), f"{f(mu)} ± {f(sg)}", f(z, 1)]
        res.append(dict(id=int(r.id), repr=r["repr"], k=r.k_sigma, det=dt, H=H, rsd=rsd, fator=fator, z=z, dentro=dentro, y=y, mu=mu, sg=sg, abaixo_lim=(y <= mu + 1.645 * sg)))
    cel.append(", ".join(amb) if amb else "–")
    rows.append(cel)
q = pd.DataFrame(res)
print(q.groupby(["repr", "k", "det"]).agg(n_acima_2s=("dentro", lambda s: int((~s).sum())), fmin=("fator", "min"), fmax=("fator", "max"), zmin=("z", "min"), zmax=("z", "max"), rmin=("rsd", "min"), rmax=("rsd", "max")).round(2).to_string())
print("dentro de 2 sigma:", q[q.dentro][["id", "det", "fator"]].to_dict("records"))
print("fator no outro local:", q[q.id.isin(q[q.dentro].id) & ~q.dentro][["id", "det", "fator", "z"]].to_dict("records"))
print("acima de 2 sigma nos dois:", int((q.groupby("id").dentro.sum() == 0).sum()), "| fator máx", q.fator.max(), "| abaixo de mu+1,645 sigma:", int(q.abaixo_lim.sum()), "de", len(q), "| RSD", q.rsd.min(), q.rsd.max())
json.dump(rows, open(out, "w"), ensure_ascii=False, indent=1)
for r in rows: print(" | ".join(r))
