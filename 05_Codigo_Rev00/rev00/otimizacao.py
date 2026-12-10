"""NSGA-II (pymoo) com variáveis mistas: 6 espessuras contínuas + ordem categórica.

min (M, V)  s.a.  g_j = mu_j + k sigma_j - log10 D_lim <= 0,  j em {r, e}

M e V são exatos (geometria.py); só as restrições usam o substituto, que é o GP
fixado de antemão, variando apenas a representação.

Saída do substituto que guia a otimização (decisão de 11/11/2026, resposta ao
Avaliador 2 do Workshop): limite superior unilateral de confiança, com
k = config.K_SIGMA_RESTRICAO = 1,645 (95%). A meta de dose é um teto, e com a
média isolada cerca de metade dos projetos sobre a fronteira tenderia a violá-la
quando recalculados. Consequência declarada: uma representação cujo GP tem sigma
maior produz fronteira mais conservadora; por isso as 20 confirmações medem tanto
a factibilidade quanto a calibração (fração factível observada contra os 95%
nominais) e o erro previsto–recalculado. k = 0 recupera a otimização pela média,
mantida como análise de sensibilidade.
"""
from __future__ import annotations

import math

import numpy as np

from . import atributos, config, geometria


def _problema(modelos, repr_nome, coef, k_sigma):
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.core.variable import Choice, Real

    lo, hi = config.ESPESSURA_MIN_CM, config.ESPESSURA_MAX_CM
    g_lim = math.log10(config.META_DOSE_MSV_H)
    variaveis = {c: Real(bounds=(lo, hi)) for c in geometria.COLUNAS_T}
    variaveis["ordem"] = Choice(options=list(range(6)))

    class Problema(ElementwiseProblem):
        def __init__(self):
            super().__init__(vars=variaveis, n_obj=2, n_ieq_constr=2)

        def _evaluate(self, x, out, *args, **kwargs):
            t = np.array([x[c] for c in geometria.COLUNAS_T], dtype=float)
            o = int(x["ordem"])
            Xr = atributos.representacao(t, o, repr_nome, coef if repr_nome == "fisica" else None)
            g = []
            for d in ("det_r", "det_e"):
                m, s = modelos[d].predict(Xr, np.array([o]), return_std=True)
                g.append(float(m[0] + k_sigma * s[0] - g_lim))
            out["F"] = [float(geometria.massa_t(t, o)), float(geometria.volume_total_m3(t, o))]
            out["G"] = g

    return Problema()


def otimizar(modelos, repr_nome, coef=None, pop=100, geracoes=200, semente=1,
             k_sigma=config.K_SIGMA_RESTRICAO):
    """Roda o NSGA-II e devolve a fronteira (DataFrame) com espessuras, ordem, M, V,
    média e desvio previstos de log10 D em cada posição e as restrições g."""
    import pandas as pd
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.mixed import (MixedVariableDuplicateElimination, MixedVariableMating,
                                  MixedVariableSampling)
    from pymoo.optimize import minimize

    prob = _problema(modelos, repr_nome, coef, k_sigma)
    alg = NSGA2(pop_size=pop, sampling=MixedVariableSampling(),
                mating=MixedVariableMating(eliminate_duplicates=MixedVariableDuplicateElimination()),
                eliminate_duplicates=MixedVariableDuplicateElimination())
    res = minimize(prob, alg, ("n_gen", geracoes), seed=semente, verbose=False)
    if res.X is None:
        return pd.DataFrame()
    xs = np.atleast_1d(res.X)
    F, G = np.atleast_2d(res.F), np.atleast_2d(res.G)
    linhas = []
    for x, f, g in zip(xs, F, G):
        t = np.array([float(x[c]) for c in geometria.COLUNAS_T])
        o = int(x["ordem"])
        lin = dict(zip(geometria.COLUNAS_T, t))
        lin.update({"ordem": o, "massa_t": f[0], "volume_m3": f[1],
                    "g_det_r": g[0], "g_det_e": g[1], "repr": repr_nome, "k_sigma": k_sigma})
        Xr = atributos.representacao(t, o, repr_nome, coef if repr_nome == "fisica" else None)
        for d in ("det_r", "det_e"):
            m, s = modelos[d].predict(Xr, np.array([o]), return_std=True)
            lin[f"mu_{d}"], lin[f"sigma_{d}"] = float(m[0]), float(s[0])
        linhas.append(lin)
    return pd.DataFrame(linhas).sort_values("volume_m3").reset_index(drop=True)


def _espacados(frente, n):
    """n projetos distintos da fronteira, espaçados uniformemente em volume,
    incluindo os dois extremos (menor e maior volume)."""
    f = frente.sort_values("volume_m3").reset_index(drop=True)
    if len(f) <= n:
        return f
    alvos = np.linspace(f["volume_m3"].iloc[0], f["volume_m3"].iloc[-1], n)
    escolhidos = []
    for a in alvos:
        livres = f.drop(index=escolhidos)
        escolhidos.append(int((livres["volume_m3"] - a).abs().idxmin()))
    return f.loc[sorted(escolhidos)].reset_index(drop=True)


def selecionar_confirmacoes(frentes, cotas=None):
    """Regra das 20 confirmações (decisão de 11/11/2026; antes, pendência #7).

    frentes: {"fisica": df, "controle": df, "bruta": df}, cada uma do GP treinado
    com as 200 configurações de desenvolvimento. Cada representação recebe sua
    cota (7/7/6, config.CONFIRMACOES_POR_REPR), com projetos espaçados em volume
    sobre a própria fronteira, extremos incluídos. Se uma fronteira tiver menos
    pontos que a cota, a sobra passa às outras, na ordem física, controle, bruta.
    A regra é determinística e fixada antes de qualquer recálculo.
    """
    import pandas as pd
    cotas = dict(cotas or config.CONFIRMACOES_POR_REPR)
    total = sum(cotas.values())
    efetivas = {r: min(c, len(frentes.get(r, []))) for r, c in cotas.items()}
    sobra = total - sum(efetivas.values())
    for r in ("fisica", "controle", "bruta"):
        if sobra <= 0:
            break
        extra = min(sobra, len(frentes.get(r, [])) - efetivas.get(r, 0))
        if extra > 0:
            efetivas[r] += extra
            sobra -= extra
    partes = []
    for r, n in efetivas.items():
        if n > 0:
            sel = _espacados(frentes[r], n).copy()
            sel["repr"] = r
            partes.append(sel)
    out = pd.concat(partes, ignore_index=True)
    out.insert(0, "id_confirmacao", np.arange(1, len(out) + 1))
    return out


def avaliar_confirmacoes(selecao, dose_recalc_log10):
    """Factibilidade e calibração das confirmações.

    dose_recalc_log10: DataFrame com id_confirmacao, log10_det_r, log10_det_e
    (recalculados no OpenMC a 2% de RSD). Devolve, por representação: fração de
    projetos factíveis nas duas posições, erro médio absoluto previsto–recalculado
    e fração de recalculados abaixo do limite superior previsto (calibração; o
    nominal é 95%).
    """
    import pandas as pd
    g_lim = math.log10(config.META_DOSE_MSV_H)
    df = selecao.merge(dose_recalc_log10, on="id_confirmacao")
    linhas = []
    for r, g in df.groupby("repr"):
        fact = (g["log10_det_r"] <= g_lim) & (g["log10_det_e"] <= g_lim)
        err = pd.concat([g["log10_det_r"] - g["mu_det_r"], g["log10_det_e"] - g["mu_det_e"]])
        cob = pd.concat([g["log10_det_r"] <= g["mu_det_r"] + g["k_sigma"] * g["sigma_det_r"],
                         g["log10_det_e"] <= g["mu_det_e"] + g["k_sigma"] * g["sigma_det_e"]])
        linhas.append({"repr": r, "n": len(g), "fracao_factivel": float(fact.mean()),
                       "erro_abs_medio_log10": float(err.abs().mean()),
                       "vies_log10": float(err.mean()),
                       "cobertura_limite_superior": float(cob.mean())})
    return pd.DataFrame(linhas)
