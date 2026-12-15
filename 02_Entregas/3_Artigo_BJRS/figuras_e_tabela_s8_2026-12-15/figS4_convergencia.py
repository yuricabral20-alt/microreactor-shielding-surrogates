# Fig. S4 (suplemento v3.7, 10/12/2026): estimativa acumulada de H*(10) nos statepoints das 18 verificações.
# (a) projeto 1001 dividido pelo valor de 6 h, com ±1 RSD aparente; (b) as 18 rodadas divididas pela meta (0,1 mSv/h).
# Dados: serie_hstar_statepoints.csv e resumo_convergencia.csv, gerados no PC (Docker) em 10/12 e conferidos na nuvem.
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import *
import numpy as np, pandas as pd
D = "/mnt/project-files/artigo-bjrs/analises-2026-12-10/convergencia_18_hstar_pc"
s = pd.read_csv(f"{D}/serie_hstar_statepoints.csv"); s = s[s.rodada.str.contains("confirmacao")].copy()
s["id"] = s.rodada.str.extract(r"run_(\d+)").astype(int)
r = pd.read_csv(f"{D}/resumo_convergencia.csv"); r = r[r.rodada.str.startswith("run_10")].copy(); r["id"] = r.rodada.str.extract(r"run_(\d+)").astype(int)
info = r.drop_duplicates("id").set_index("id")
COR = {"det_r": "#0072B2", "det_e": "#D55E00"}; MK = {"det_r": "o", "det_e": "s"}; NOME = {"det_r": "Radial", "det_e": "Axial"}
fig = plt.figure(figsize=(6.7, 8.6))
gs = fig.add_gridspec(2, 1, height_ratios=[1, 2.35], hspace=0.22)
ax = fig.add_subplot(gs[0]); g = s[s.id == 1001].sort_values("lotes"); g = g[g.lotes > 20]
for d in ("det_r", "det_e"):
    H = g[f"{d}_H_mSv_h"].to_numpy(); rs = g[f"{d}_rsd_H"].to_numpy(); L = g.lotes.to_numpy(); ok = H > 0
    y = H[ok] / H[-1]; e = y * rs[ok]
    ax.errorbar(L[ok], y, yerr=[np.minimum(e, 0.95 * y), e], color=COR[d], marker=MK[d], ms=3, lw=1, capsize=2, label=NOME[d])
ax.axvspan(10, 2000, color="0.9", zorder=0); ax.axhline(1, color="k", lw=0.6)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(500, 6e4)
ax.set_xlabel("Batches"); ax.set_ylabel("Ḣ*(10) / 6 h value"); ax.set_title("(a) Design 1001", loc="left")
ax.legend(frameon=False, loc="lower right")
sub = gs[1].subgridspec(3, 6, hspace=0.42, wspace=0.12)
for i, idn in enumerate(sorted(s.id.unique())):
    a = fig.add_subplot(sub[i // 6, i % 6]); g = s[s.id == idn].sort_values("lotes"); g = g[g.lotes > 20]
    Lf = g.lotes.max()
    for d in ("det_r", "det_e"):
        H = g[f"{d}_H_mSv_h"].to_numpy(); L = g.lotes.to_numpy(); ok = H > 0
        a.plot(L[ok], H[ok] / 0.1, color=COR[d], marker=MK[d], ms=1.8, lw=0.8)
    a.axvspan(10, 2000, color="0.9", zorder=0); a.axvline(0.5 * Lf, color="0.4", lw=0.5, ls=":")
    a.axhline(1, color="k", lw=0.6)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(500, 6e4); a.set_ylim(1e-2, 1e3)
    a.tick_params(labelsize=6, length=2)
    if i % 6: a.set_yticklabels([])
    if i < 12: a.set_xticklabels([])
    rp = info.loc[idn, "repr"]; k = str(info.loc[idn, "k"]).replace(",", ".")
    a.set_title(f"{idn}\n{ {'fisica': 'Physics', 'controle': 'Control', 'bruta': 'Raw'}[rp]}, k = {k}", fontsize=6, pad=2, linespacing=1.1)
fig.text(0.5, 0.035, "Batches", ha="center"); fig.text(0.015, 0.36, "Ḣ*(10) / target", rotation=90, va="center")
fig.text(0.02, 0.665, "(b) All 18 verification runs", fontsize=9)
fig.subplots_adjust(left=0.1, right=0.98, top=0.96, bottom=0.07)
fig.savefig(f"{OUT}/figS4_convergencia_hstar.png"); print("ok")
