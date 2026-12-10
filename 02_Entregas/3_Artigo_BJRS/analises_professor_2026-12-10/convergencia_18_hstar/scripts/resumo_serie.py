"""Resumo descritivo das séries de H*(10) e figuras. Só leitura dos dados; grava em /out."""
import csv, math, sys
import numpy as np
S = list(csv.DictReader(open("/out/serie_hstar_statepoints.csv")))
for r in S:
    for k in r:
        if k != "rodada": r[k] = float(r[k])
rods = sorted({r["rodada"] for r in S}, key=lambda x: (not x.startswith("rev00"), x))
# 1) conferência do último statepoint contra os CSV gravados
ref = {}
for l in csv.DictReader(open("/work/03_OpenMC/trabalho/rev00/confirmacao/hstar10_confirmacao.csv")):
    ref[f"rev00/confirmacao/run_{l['id']}/producao"] = l
import glob, os
for f in glob.glob("/work/03_OpenMC/trabalho/e11_replicas/*/hstar10.csv"):
    l = next(csv.DictReader(open(f))); d = os.path.basename(os.path.dirname(f))
    run = glob.glob(os.path.join(os.path.dirname(f), "run_*"))[0]
    ref[f"e11_replicas/{d}/{os.path.basename(run)}/producao"] = l
maxdif = 0.0
for rod in rods:
    ult = [r for r in S if r["rodada"] == rod][-1]
    for d in ("det_r", "det_e"):
        a, b = ult[f"{d}_log10_H"], float(ref[rod][f"{d}_log10_Hstar"])
        maxdif = max(maxdif, abs(a - b))
print(f"conferência: maior |diferença| de log10 H final contra os CSV gravados = {maxdif:.2e} ({len(rods)} rodadas)")
# 2) métricas descritivas por rodada e detector
conf = {l["id"]: l for l in csv.DictReader(open("/work/05_Codigo_Rev00/analise_artigo/confirmacoes_18.csv"))}
out = []
for rod in rods:
    s = [r for r in S if r["rodada"] == rod]
    L = np.array([r["lotes"] for r in s]); Lf = L[-1]
    for d in ("det_r", "det_e"):
        H = np.array([r[f"{d}_H_mSv_h"] for r in s]); rsd = np.array([r[f"{d}_rsd_H"] for r in s])
        Hf = H[-1]
        seg = L >= 0.5 * Lf
        camp = np.flatnonzero(L <= 2000)
        ic = camp[-1] if len(camp) and L[camp[-1]] > 20 else None
        lg = np.log10(np.where(H > 0, H, np.nan))
        saltos = np.abs(np.diff(lg[L > 20])) if (L > 20).sum() > 1 else np.array([np.nan])
        lin = {"rodada": rod.split("/")[-2] if "e11" not in rod else rod.split("/")[1], "detector": d,
               "lotes_finais": int(Lf), "H_final_mSv_h": Hf, "fator_sobre_meta": Hf / 0.1, "rsd_final": rsd[-1],
               "lotes_orcamento_campanha": int(L[ic]) if ic is not None else "",
               "razao_H_orcamento_campanha_sobre_final": H[ic] / Hf if ic is not None else "",
               "rsd_no_orcamento_campanha": rsd[ic] if ic is not None else "",
               "n_pontos_2a_metade": int(seg.sum()),
               "min_razao_2a_metade": float(np.min(H[seg] / Hf)), "max_razao_2a_metade": float(np.max(H[seg] / Hf)),
               "todos_2a_metade_acima_da_meta": bool(np.all(H[seg] > 0.1)),
               "maior_salto_log10_entre_pontos": float(np.nanmax(saltos))}
        if rod.startswith("rev00"):
            c = conf[rod.split("_")[1].split("/")[0]]
            lin.update({"repr": c["repr"], "k": c["k"], "posicao": c["posicao"]})
        out.append(lin)
cols = list(out[0].keys()) + [c for c in ("repr", "k", "posicao") if c not in out[0]]
with open("/out/resumo_convergencia.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(out)
v = [o for o in out if o["rodada"].startswith("run_10")]
print("18 verificações, 36 pares projeto-detector:")
print("  todos os pontos da 2a metade acima da meta:", sum(o["todos_2a_metade_acima_da_meta"] for o in v), "de", len(v))
for d in ("det_r", "det_e"):
    vv = [o for o in v if o["detector"] == d]
    print(f"  {d}: razão (2a metade) min {min(o['min_razao_2a_metade'] for o in vv):.3f} max {max(o['max_razao_2a_metade'] for o in vv):.2f}; "
          f"RSD final {min(o['rsd_final'] for o in vv):.2f}-{max(o['rsd_final'] for o in vv):.2f}; "
          f"razão no orçamento da campanha mediana {np.median([o['razao_H_orcamento_campanha_sobre_final'] for o in vv]):.3f} "
          f"faixa {min(o['razao_H_orcamento_campanha_sobre_final'] for o in vv):.3f}-{max(o['razao_H_orcamento_campanha_sobre_final'] for o in vv):.2f}")
nao = [(o["rodada"], o["detector"], round(o["min_razao_2a_metade"] * o["fator_sobre_meta"], 2)) for o in v if not o["todos_2a_metade_acima_da_meta"]]
print("  pares com algum ponto da 2a metade abaixo da meta (rodada, detector, menor H/meta):", nao)
# 3) figuras
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=200)
s = [r for r in S if r["rodada"] == "rev00/confirmacao/run_1001/producao"]
L = np.array([r["lotes"] for r in s])
for d, nm, mk in (("det_r", "Radial", "o"), ("det_e", "Axial", "s")):
    H = np.array([r[f"{d}_H_mSv_h"] for r in s]); rs = np.array([r[f"{d}_rsd_H"] for r in s]); q = H / H[-1]
    ax.errorbar(L, q, yerr=q * rs, marker=mk, ms=3, lw=1, capsize=2, label=nm)
ax.axhline(1, color="k", lw=0.6); ax.axvspan(0, 2000, color="0.9", zorder=0)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Batches"); ax.set_ylabel("Running H*(10) rate / 6 h value")
ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig("/out/fig4b_candidata_1001_hstar.png")
fig, axs = plt.subplots(3, 6, figsize=(13, 6.5), dpi=150, sharex=True, sharey=True)
for i, a in enumerate(axs.flat):
    rid = 1001 + i; s = [r for r in S if r["rodada"] == f"rev00/confirmacao/run_{rid}/producao"]
    L = np.array([r["lotes"] for r in s])
    for d, nm, mk in (("det_r", "Radial", "o"), ("det_e", "Axial", "s")):
        H = np.array([r[f"{d}_H_mSv_h"] for r in s]); a.plot(L, H / 0.1, marker=mk, ms=2, lw=0.8, label=nm)
    a.axhline(1, color="r", lw=0.6); a.set_xscale("log"); a.set_yscale("log"); a.axvspan(0, 2000, color="0.9", zorder=0)
    c = conf[str(rid)]; a.set_title(f"{rid} {c['repr']} k={c['k']}", fontsize=7)
axs[0, 0].legend(fontsize=6, frameon=False)
fig.supxlabel("Batches"); fig.supylabel("Running H*(10) rate / 0.1 mSv/h target"); fig.tight_layout()
fig.savefig("/out/figS2_convergencia_18_hstar.png")
print("figuras gravadas")
