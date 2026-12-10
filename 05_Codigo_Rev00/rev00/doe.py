"""Planejamento experimental (Passo 5): 200 de desenvolvimento + 80 de teste.

As 20 de confirmação NÃO entram aqui: são projetos selecionados na frente de
Pareto, depois da otimização (resumo expandido, Seção 2.7).

Dois esquemas, ambos com sementes fixas e ordens equilibradas:

  "lhs"          Hipercubo latino nas seis espessuras, critério maximin (melhor
                 de muitas réplicas). Marginais uniformes por espessura, mas os
                 totais T_r e T_e se concentram no meio da faixa (soma de três
                 uniformes), o que sub-amostra 69 e 201 cm.

  "estratificado" (padrão; é o que o resumo expandido prevê)
                 Hipercubo latino nos totais (T_r, T_e), que ficam uniformes em
                 [69, 201]; a repartição de cada total entre as três camadas é
                 sorteada de modo uniforme sobre o conjunto admissível (cada
                 espessura em [23, 67] e soma igual ao total). Entre muitas
                 réplicas, fica a de maior distância mínima entre pontos (maximin)
                 no espaço das seis espessuras normalizadas.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist

from . import config, geometria


def _lhs(n, d, rng):
    """Hipercubo latino em [0,1]^d (centro aleatório dentro de cada estrato)."""
    u = (rng.random((n, d)) + np.arange(n)[:, None]) / n
    for j in range(d):
        u[:, j] = u[rng.permutation(n), j]
    return u


def _reparte(total, lo, hi, rng):
    """Sorteia (x1, x2, x3) uniforme em {lo <= xi <= hi, soma = total}."""
    u = total - 3 * lo                 # folga a distribuir, em [0, 3 (hi - lo)]
    w = hi - lo
    espelhar = u > 1.5 * w             # simetria: lado alto vira lado baixo
    alvo = 3 * w - u if espelhar else u
    for _ in range(100000):
        x = rng.dirichlet(np.ones(3)) * alvo
        if np.all(x <= w):
            break
    else:  # pragma: no cover
        raise RuntimeError("repartição não encontrada")
    x = w - x if espelhar else x
    return lo + x


def _desenho_estratificado(n, rng, lo, hi):
    U = _lhs(n, 2, rng)
    T = 3 * lo + U * 3 * (hi - lo)     # T_r, T_e uniformes em [3lo, 3hi]
    t = np.empty((n, 6))
    for i in range(n):
        t[i, :3] = _reparte(T[i, 0], lo, hi, rng)
        t[i, 3:] = _reparte(T[i, 1], lo, hi, rng)
    return t


def _desenho_lhs(n, rng, lo, hi):
    return lo + _lhs(n, 6, rng) * (hi - lo)


def _contagens_ordens(n_desenv, n_teste):
    def reparte(n):
        base, resto = divmod(n, 6)
        return np.array([base + (1 if k < resto else 0) for k in range(6)])
    return reparte(n_desenv), reparte(n_teste)


def gerar(esquema="estratificado", n_desenv=config.N_DESENV, n_teste=config.N_TESTE,
          lo=config.ESPESSURA_MIN_CM, hi=config.ESPESSURA_MAX_CM, replicas=300,
          semente=config.SEMENTE_DOE):
    """Gera o DOE. Retorna dict com t (n,6), ordem (n,), conjunto (n,) e diagnósticos."""
    rng = np.random.default_rng(semente)
    n = n_desenv + n_teste
    gerador = _desenho_estratificado if esquema == "estratificado" else _desenho_lhs
    melhor, dmin_melhor = None, -1.0
    for _ in range(replicas):
        t = gerador(n, rng, lo, hi)
        dmin = pdist((t - lo) / (hi - lo)).min()
        if dmin > dmin_melhor:
            melhor, dmin_melhor = t, dmin
    t = melhor

    # Ordens equilibradas, separadas por conjunto, e partição desenv/teste.
    c_dev, c_tes = _contagens_ordens(n_desenv, n_teste)
    rotulos = np.concatenate([np.repeat(np.arange(6), c_dev + c_tes)])
    rng.shuffle(rotulos)
    conjunto = np.empty(n, dtype="<U6")
    for k in range(6):
        idx = np.flatnonzero(rotulos == k)
        idx = rng.permutation(idx)
        conjunto[idx[:c_dev[k]]] = "desenv"
        conjunto[idx[c_dev[k]:]] = "teste"
    return {"t": t, "ordem": rotulos, "conjunto": conjunto, "dmin": dmin_melhor,
            "esquema": esquema, "semente": semente}


def sequencias_aninhadas(ids_desenv, ordens_desenv, n_seq=config.N_SEQUENCIAS,
                         semente=config.SEMENTE_DOE + 1):
    """Dez permutações do desenvolvimento; os subconjuntos 25 ⊂ 50 ⊂ 100 são prefixos.

    Cada permutação intercala as seis ordens (rodízio), de modo que qualquer
    prefixo tem as ordens tão equilibradas quanto possível (25 -> 4 ou 5 por ordem).
    """
    rng = np.random.default_rng(semente)
    ids_desenv = np.asarray(ids_desenv)
    ordens_desenv = np.asarray(ordens_desenv)
    seqs = []
    for _ in range(n_seq):
        filas = {k: list(rng.permutation(ids_desenv[ordens_desenv == k])) for k in range(6)}
        seq = []
        while any(filas.values()):
            for k in rng.permutation(6):
                if filas[k]:
                    seq.append(filas[k].pop())
        seqs.append(np.array(seq))
    return np.array(seqs)


def diagnostico(t, lo=config.ESPESSURA_MIN_CM, hi=config.ESPESSURA_MAX_CM, n_faixas=6):
    """Contagem por faixa de espessura total e de espessura individual."""
    Tr, Te = geometria.totais(t)
    bordas_T = np.linspace(3 * lo, 3 * hi, n_faixas + 1)
    bordas_t = np.linspace(lo, hi, n_faixas + 1)
    return {
        "faixas_T_cm": bordas_T.round(1).tolist(),
        "contagem_Tr": np.histogram(Tr, bordas_T)[0].tolist(),
        "contagem_Te": np.histogram(Te, bordas_T)[0].tolist(),
        "faixas_t_cm": bordas_t.round(1).tolist(),
        "contagem_t_por_coluna": [np.histogram(t[:, j], bordas_t)[0].tolist() for j in range(6)],
        "dmin_normalizada": float(pdist((t - lo) / (hi - lo)).min()),
    }
