"""Veredito pareado (Wilcoxon), correção para comparações múltiplas e custo amostral.

Pendência #8: erro-alvo e correção. Holm é o padrão aqui por controlar o erro
de família sem supor independência; a família e o método são parâmetros.
Com 10 sequências o menor p bilateral exato é 2/2^10 ~ 0,002. No treino com 200
todas as sequências coincidem: a comparação é só descritiva.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def holm(p):
    p = np.asarray(p, dtype=float)
    ordem = np.argsort(p)
    m = len(p)
    aj = np.empty(m)
    acum = 0.0
    for k, i in enumerate(ordem):
        acum = max(acum, min(1.0, (m - k) * p[i]))
        aj[i] = acum
    return aj


def comparacoes_pareadas(df, a="fisica", b="controle", metrica="rmse", tamanhos=(25, 50, 100)):
    """Diferença pareada a - b por sequência; negativo favorece a."""
    linhas = []
    for (n, d, m), g in df[df["n"].isin(tamanhos)].groupby(["n", "det", "modelo"]):
        pa = g[g["repr"] == a].set_index("seq")[metrica]
        pb = g[g["repr"] == b].set_index("seq")[metrica]
        comum = pa.index.intersection(pb.index)
        dif = (pa.loc[comum] - pb.loc[comum]).to_numpy()
        if len(dif) < 2 or np.allclose(dif, 0):
            p = np.nan
        else:
            p = float(wilcoxon(dif, alternative="two-sided", method="exact").pvalue)
        linhas.append({"comparacao": f"{a} - {b}", "n": n, "det": d, "modelo": m,
                       "n_seq": len(dif), "mediana_dif": float(np.median(dif)),
                       "media_dif": float(np.mean(dif)), "seq_favoraveis_a": int(np.sum(dif < 0)),
                       "p_wilcoxon": p})
    out = pd.DataFrame(linhas)
    ok = out["p_wilcoxon"].notna()
    out.loc[ok, "p_holm"] = holm(out.loc[ok, "p_wilcoxon"])
    return out


def descritivo_200(df, metrica="rmse"):
    g = df[df["n"] == df["n"].max()]
    return g.pivot_table(index=["det", "modelo"], columns="repr", values=metrica)


def custo_amostral(df, erro_alvo, metrica="rmse"):
    """Menor tamanho de treino cuja mediana entre sequências atinge o erro-alvo."""
    med = df.groupby(["det", "modelo", "repr", "n"])[metrica].median().reset_index()
    linhas = []
    for (d, m, r), g in med.groupby(["det", "modelo", "repr"]):
        ok = g[g[metrica] <= erro_alvo]["n"]
        linhas.append({"det": d, "modelo": m, "repr": r,
                       "n_minimo": int(ok.min()) if len(ok) else "não alcançado"})
    return pd.DataFrame(linhas)
