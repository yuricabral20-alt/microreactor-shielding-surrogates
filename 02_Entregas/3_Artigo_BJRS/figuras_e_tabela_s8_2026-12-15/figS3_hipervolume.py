# Fig. S3 (suplemento v3.7, 10/12/2026): hipervolume por geração das seis execuções do NSGA-II,
# normalizado pelo valor da geração 200. Dados: ~/an/saida/hv_geracoes.csv (GP com BLAS de 1 thread).
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import *
import pandas as pd
h = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/an/saida/hv_geracoes.csv"))
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for (r, k), g in h.groupby(["repr", "k"]):
    g = g.sort_values("geracao"); fin = g.hv.iloc[-1]
    ax.plot(g.geracao, g.hv / fin, color=CR[r], ls="-" if k > 0 else "--", lw=1.1,
            label=f"{REP[r]}, k = {k:g}")
    print(r, k, "gen 150 -> 200: +%.2f %%" % (100 * (fin / g[g.geracao == 150].hv.iloc[0] - 1)))
ax.axvspan(150, 200, color="0.9", zorder=0)
ax.set_xlabel("Generation"); ax.set_ylabel("Hypervolume / value at generation 200")
ax.set_xlim(0, 200); ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/figS3_hipervolume_geracoes.png"); print("ok")
