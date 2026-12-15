# Fig. 2 da v3.7 (10/12/2026): versão em uma linha, sem o painel da estimativa acumulada do 1001
# (que vai para o suplemento junto com a convergência das 18). Mesmos dados e mesmo desenho do fig4.py.
# 15/12/2026 (parecer final, projetos 1009 e 1016 reclassificados): o rótulo dos losangos na legenda passa de
# "Ambiguous design" para "Not confirmed, within 2σMC at one location". Dados e desenho iguais. Saída com nome novo.
# Versão anterior: fig_pareto_3paineis_versao-2026-12-10.py.
# Uso: python fig_pareto_3paineis.py <raiz> [saida.png]  (raiz com cod/analise_artigo, cod/doe e openmc/trabalho/rev00/campanha)
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import *
import numpy as np, pandas as pd
from matplotlib.lines import Line2D
R = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/an")
A = f"{R}/cod/analise_artigo"
c = pd.read_csv("/mnt/project-files/knowledge/claude/confirmacoes/classificacao_oficial_18_2026-12-07.csv")
q = pd.read_csv(f"{A}/confirmacoes_18.csv")
c = c.merge(q[["id", "mu_det_r", "sigma_det_r", "mu_det_e", "sigma_det_e"]], on="id")
assert np.allclose(c.mu_det_r - c.y_r, c.err_r) and np.allclose(c.mu_det_e - c.y_e, c.err_e)
d = pd.read_csv(f"{R}/cod/doe/doe_rev00.csv"); h = pd.read_csv(f"{R}/openmc/trabalho/rev00/campanha/hstar10_refinado_poster_2026-11-15.csv")
m = d.merge(h, on="id"); m = m[m.conjunto == "desenv"]
fac = m[(m.det_r_log10_Hstar <= -1) & (m.det_e_log10_Hstar <= -1)]
print("factíveis desenv:", len(fac), "massa mínima:", round(fac.massa_t.min(), 1))
fig = plt.figure(figsize=(6.3, 3.35))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1], wspace=0.42)
ax = fig.add_subplot(gs[0, 0]); FR = {}
for k, pasta, fill in ((1.645, "otim_k1645_g200", True), (0.0, "otim_k0_g200", False)):
    for r in REP:
        f = pd.read_csv(f"{A}/{pasta}/frente_{r}.csv").sort_values("massa_t")
        ln, = ax.plot(f.massa_t, f.volume_m3, color=CR[r], lw=0.9, ls="-" if fill else "--", marker=MR[r], ms=2.5,
                      mfc=CR[r] if fill else "white", mew=0.6, zorder=2)
        FR[(r, k)] = ln
g = c[c.classe == "nao_factivel"]; hi_ = ax.scatter(g.massa, g.vol, s=42, facecolors="none", edgecolors="k", linewidths=0.8, zorder=3)
g = c[c.classe == "ambiguo"]; ha_ = ax.scatter(g.massa, g.vol, s=60, marker="D", facecolors="none", edgecolors="k", linewidths=1.0, zorder=3)
ax.set_xlabel("Shield mass (t)"); ax.set_ylabel("Shield volume (m$^3$)")
ax.set_title("(a) Pareto fronts", loc="left")
ax.annotate(f"Lightest feasible\ndevelopment\ndesign: {fac.massa_t.min():.0f} t", xy=(1227, 271.5), xytext=(1200, 276),
            fontsize=7, ha="right", va="center", arrowprops=dict(arrowstyle="->", lw=0.7))
ax.set_xlim(1040, 1228); ax.set_ylim(267, 304); ax.grid(alpha=0.25, lw=0.4)
ORDF = [(r, k) for r in REP for k in (1.645, 0.0)]
POS = {"menor_volume": -0.24, "central": 0.0, "maior_volume": 0.24}
CURTO = {"bruta": "Raw", "controle": "Control", "fisica": "Physics"}
for j, (k, nome) in enumerate((("r", "radial"), ("e", "axial"))):
    ax = fig.add_subplot(gs[0, j + 1])
    for i, (r, kk) in enumerate(ORDF):
        g = c[(c.repr == r) & (c.k == kk)]
        for _, row in g.iterrows():
            x = i + POS[row.pos]; smc = row[f"rsd_{k}"] / np.log(10); amb = row[f"cls_{k}"] == "amb"
            ax.errorbar(x, row[f"y_{k}"], yerr=2 * smc, fmt=MR[r], ms=4, color=CR[r], mfc=CR[r] if kk else "white",
                        mec="k" if amb else CR[r], mew=1.2 if amb else 0.8, elinewidth=0.7, capsize=1.6, zorder=3)
            ax.plot([x - 0.1, x + 0.1], [row[f"mu_det_{k}"]] * 2, color="k", lw=1.6, zorder=4)
    ax.axhline(-1, color="k", ls="--", lw=0.8)
    ax.set_xticks(range(6)); ax.set_xticklabels([f"{kk:g}" for r, kk in ORDF], fontsize=7)
    for p, r in enumerate(REP):
        ax.text(2 * p + 0.5, -0.13, CURTO[r], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7)
        if p: ax.axvline(2 * p - 0.5, color="0.75", lw=0.6)
    ax.text(-0.04, -0.03, "k =", transform=ax.transAxes, ha="right", va="top", fontsize=7)
    ax.set_xlim(-0.5, 5.5); ax.set_ylim(-2.0, 2.0); ax.grid(axis="y", alpha=0.25, lw=0.4)
    ax.set_title(f"({'bc'[j]}) Verification, {nome}", loc="left")
    if j == 0: ax.set_ylabel("log$_{10}$ H*(10) rate (mSv/h)")
hs = [FR[(r, kk)] for r in REP for kk in (1.645, 0.0)]
ls = [f"{REP[r]}, k = {kk:g}" for r in REP for kk in (1.645, 0.0)]
hs += [hi_, ha_, Line2D([], [], color="0.3", marker="o", ls="none", ms=4), Line2D([], [], color="k", lw=1.6), Line2D([], [], color="k", ls="--", lw=0.8)]
ls += ["Design not confirmed, panel (a)", "Not confirmed, within 2σ$_{MC}$ at one location", "Recalculated value ± 2σ$_{MC}$", "GP mean μ", "Target, 0.1 mSv/h"]
fig.legend(hs, ls, ncol=3, loc="lower center", frameon=False, fontsize=7, columnspacing=1.0, handletextpad=0.4, handlelength=2.2)
fig.subplots_adjust(bottom=0.36, top=0.92, left=0.09, right=0.99)
fig.savefig(sys.argv[2] if len(sys.argv) > 2 else f"{OUT}/fig3_pareto_verificacao_3paineis_2026-12-15.png")
print("ok")
