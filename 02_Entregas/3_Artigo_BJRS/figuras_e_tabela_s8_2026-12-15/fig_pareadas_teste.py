# Figura 2 do corpo (lote 24, 15/12/2026): diferenças pareadas de RMSE de teste, no lugar da antiga Tabela 3.
# Decisão do Yuri em 15/12 (cartão), em resposta à pergunta do professor sobre ter poucas figuras.
# Uso: python3 fig_pareadas_teste.py <raiz do repositório microreactor-shielding-surrogates> [saida.png]
# Lê metricas_teste_congelado.csv (RMSE por sequência) e tabela_pareada_teste.csv (mediana e p de Holm, para conferir e para o preenchimento).
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R = sys.argv[1] + "/05_Codigo_Rev00/analise_artigo/teste_reservado"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/mnt/project-files/figuras/fig_pareadas_teste.png"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.6, "savefig.dpi": 600})
m = pd.read_csv(f"{R}/metricas_teste_congelado.csv"); m = m[m.n < 200]
T = pd.read_csv(f"{R}/analise/tabela_pareada_teste.csv"); T = T[T.tipo == "principal"].set_index(["comparacao", "modelo", "det", "n"])
w = m.pivot_table(index=["modelo", "det", "n", "seq"], columns="repr", values="rmse")
D = {"fisica - controle": w.fisica - w.controle, "fisica - bruta": w.fisica - w.bruta}
COR = {"fisica - controle": "#0072B2", "fisica - bruta": "#E69F00"}; MK = {"fisica - controle": "s", "fisica - bruta": "o"}
NOME = {"fisica - controle": "Physics − control", "fisica - bruta": "Physics − raw"}
DX = {"fisica - controle": -0.17, "fisica - bruta": 0.17}; LIM = 0.5
PAINEL = [("gp", "det_r", "GP, radial"), ("gp", "det_e", "GP, axial"), ("catboost", "det_r", "CatBoost, radial"), ("catboost", "det_e", "CatBoost, axial")]
fig, axs = plt.subplots(1, 4, figsize=(6.5, 2.35), sharey=True); fora = 0; cheios = []
for ax, (mo, dt, tit) in zip(axs, PAINEL):
    ax.axhline(0, color="0.3", lw=0.7, zorder=1)
    for c, serie in D.items():
        for k, n in enumerate((25, 50, 100)):
            v = serie.loc[(mo, dt, n)].values; assert len(v) == 10
            med = float(np.median(v)); linha = T.loc[(c, mo, dt, n)]
            assert abs(med - linha.mediana_dif) < 1e-12 and int((v < 0).sum()) == int(linha.seq_favoraveis_a)
            x = k + DX[c]; dentro = np.abs(v) <= LIM
            ax.scatter(np.full(dentro.sum(), x) + np.linspace(-0.06, 0.06, 10)[dentro], v[dentro], s=7, color=COR[c], alpha=0.45, lw=0, zorder=2)
            for sinal, mk in ((1, "^"), (-1, "v")):      # fora da escala: um triângulo na borda com a contagem
                q = int(((~dentro) & (np.sign(v) == sinal)).sum()); fora += q
                if q:
                    ax.scatter([x], [sinal * LIM * 0.955], marker=mk, s=20, color=COR[c], lw=0, zorder=2)
                    ax.text(x + 0.11, sinal * LIM * 0.955, str(q), fontsize=6.5, color=COR[c], va="center", ha="left")
            cheio = linha.p_holm < 0.05
            if cheio: cheios.append((c, mo, dt, n, round(med, 3), round(float(linha.p_holm), 3)))
            ax.scatter([x], [med], marker=MK[c], s=38, facecolor=(COR[c] if cheio else "white"), edgecolor=("k" if cheio else COR[c]), lw=(0.6 if cheio else 1.3), zorder=3)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["25", "50", "100"]); ax.set_xlim(-0.55, 2.55); ax.set_ylim(-LIM, LIM)
    ax.set_title(tit); ax.grid(axis="y", alpha=0.25, lw=0.4)
axs[0].set_ylabel("Paired difference in test RMSE")
hs = [Line2D([], [], ls="", marker=MK[c], mfc="white", mec=COR[c], mew=1.3, ms=6) for c in D] + \
     [Line2D([], [], ls="", marker="s", mfc="0.35", mec="k", mew=0.6, ms=6), Line2D([], [], ls="", marker="o", mfc="0.5", mec="none", ms=3, alpha=0.6)]
fig.legend(hs, [NOME[c] for c in D] + ["Filled: Holm-adjusted p < 0.05", "One sequence"], ncol=4, loc="upper center", frameon=False,
           columnspacing=1.2, handletextpad=0.3, bbox_to_anchor=(0.5, 1.0))
fig.supxlabel("Training configurations, n", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=0.6)
fig.savefig(OUT); print("ok", OUT, "| pontos fora de ±%.1f:" % LIM, fora, "| medianas cheias:", cheios)
