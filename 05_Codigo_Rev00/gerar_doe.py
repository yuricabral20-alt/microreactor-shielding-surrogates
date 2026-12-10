#!/usr/bin/env python3
"""Gera o DOE (200 + 80), as dez sequências aninhadas e os diagnósticos.

Uso:  python3 gerar_doe.py            (esquema estratificado, padrão)
      python3 gerar_doe.py --esquema lhs
Não precisa de OpenMC. Saídas em doe/.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev00 import config, doe, geometria  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--esquema", choices=("estratificado", "lhs"), default="estratificado")
    ap.add_argument("--saida", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "doe"))
    ap.add_argument("--figura", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.saida, exist_ok=True)

    d = doe.gerar(esquema=a.esquema)
    t, ordem, conj = d["t"], d["ordem"], d["conjunto"]
    n = len(t)
    massa = geometria.massa_t(t, ordem)
    vol = geometria.volume_total_m3(t, ordem)
    Tr, Te = geometria.totais(t)

    # ids: desenvolvimento 1..200, teste 201..280 (ordem estável)
    ordem_ids = np.concatenate([np.flatnonzero(conj == "desenv"), np.flatnonzero(conj == "teste")])
    sufixo = "" if a.esquema == "estratificado" else "_lhs"
    arq = os.path.join(a.saida, f"doe_rev00{sufixo}.csv")
    with open(arq, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "conjunto", "ordem", "ordem_nome", *geometria.COLUNAS_T,
                    "T_r", "T_e", "massa_t", "volume_m3"])
        for novo, i in enumerate(ordem_ids, start=1):
            w.writerow([novo, conj[i], int(ordem[i]), geometria.NOMES_ORDENS[ordem[i]],
                        *[f"{x:.4f}" for x in t[i]], f"{Tr[i]:.4f}", f"{Te[i]:.4f}",
                        f"{massa[i]:.3f}", f"{vol[i]:.3f}"])

    ids_dev = np.arange(1, config.N_DESENV + 1)
    ordens_dev = ordem[ordem_ids[: config.N_DESENV]]
    seqs = doe.sequencias_aninhadas(ids_dev, ordens_dev)
    with open(os.path.join(a.saida, f"sequencias{sufixo}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sequencia"] + [f"pos{k + 1}" for k in range(seqs.shape[1])])
        for s, linha in enumerate(seqs, start=1):
            w.writerow([s, *linha.tolist()])

    diag = doe.diagnostico(t)
    diag.update({
        "esquema": a.esquema, "semente": d["semente"], "n_total": int(n),
        "ordens_desenv": np.bincount(ordem[conj == "desenv"], minlength=6).tolist(),
        "ordens_teste": np.bincount(ordem[conj == "teste"], minlength=6).tolist(),
        "ordens_nos_prefixos_25": [np.bincount(ordens_dev[s[:25] - 1], minlength=6).tolist()
                                   for s in seqs],
        "massa_t_min_max": [float(massa.min()), float(massa.max())],
        "volume_m3_min_max": [float(vol.min()), float(vol.max())],
    })
    with open(os.path.join(a.saida, f"diagnostico{sufixo}.json"), "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)
    print(json.dumps({k: diag[k] for k in ("contagem_Tr", "contagem_Te", "dmin_normalizada",
                                           "ordens_desenv", "ordens_teste")}, indent=1))

    if a.figura:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
        for c, mk, rot in (("desenv", "o", "desenvolvimento (200)"), ("teste", "^", "teste (80)")):
            m = conj == c
            ax[0].scatter(Tr[m], Te[m], s=12, marker=mk, label=rot, alpha=0.8)
        ax[0].set_xlabel("$T_r$ (cm)"); ax[0].set_ylabel("$T_e$ (cm)"); ax[0].legend(fontsize=8)
        bins = np.linspace(69, 201, 12)
        ax[1].hist([Tr, Te], bins=bins, label=["$T_r$", "$T_e$"]); ax[1].legend(fontsize=8)
        ax[1].set_xlabel("espessura total (cm)"); ax[1].set_ylabel("configurações")
        ax[2].hist(t.ravel(), bins=np.linspace(23, 67, 12), color="gray")
        ax[2].set_xlabel("espessura de camada (cm)")
        fig.suptitle(f"DOE Rev.00, esquema {a.esquema}")
        fig.tight_layout()
        fig.savefig(os.path.join(a.saida, f"doe{sufixo}.png"), dpi=150)
    print("Arquivos em", a.saida)


if __name__ == "__main__":
    main()
