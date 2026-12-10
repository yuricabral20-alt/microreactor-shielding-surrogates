"""Geometria do invólucro idealizado (Rev.00): dimensões, volume e massa exatos.

Convenções
----------
- Unidades: cm e g/cm3 na entrada; massa em toneladas (t) e volume em m3 na saída.
- Direção radial (r): faces laterais do contêiner, eixos y e z.
- Direção axial (e): pontas do contêiner, eixo x.
- Camada 1 é a mais interna (encostada no contêiner); camada 3 a mais externa.
- Vetor de espessuras na ordem fixa do resumo expandido:
      t = (t_c_r, t_a_r, t_p_r, t_c_e, t_a_e, t_p_e)
  c = concreto, a = aço 1008, p = polietileno borado.
- A ordem de empilhamento o (0..5) diz qual material ocupa cada camada, de dentro
  para fora, e é comum às duas direções.

Equações (resumo expandido, Eqs. 1 e 4):
    X_k = X_{k-1} + 2 t_{k,e};  Y_k = Y_{k-1} + 2 t_{k,r};  Z_k = Z_{k-1} + 2 t_{k,r}
    V_k = X_k Y_k Z_k - X_{k-1} Y_{k-1} Z_{k-1};  M = sum_k rho_k V_k
"""
from __future__ import annotations

from itertools import permutations

import numpy as np

from . import config

MATERIAIS = ("c", "a", "p")  # ordem das colunas do vetor t
# As 6 ordens de empilhamento, de dentro para fora, em ordem lexicográfica fixa.
# o=0: c,a,p | o=1: c,p,a | o=2: a,c,p | o=3: a,p,c | o=4: p,c,a | o=5: p,a,c
ORDENS = tuple(permutations(MATERIAIS))
NOMES_ORDENS = tuple("-".join(o) for o in ORDENS)

COLUNAS_T = ("t_c_r", "t_a_r", "t_p_r", "t_c_e", "t_a_e", "t_p_e")


def _como_matriz(t):
    t = np.asarray(t, dtype=float)
    unico = t.ndim == 1
    t = np.atleast_2d(t)
    if t.shape[1] != 6:
        raise ValueError("São esperadas 6 espessuras por configuração.")
    return t, unico


def _como_ordens(o, n):
    o = np.broadcast_to(np.asarray(o, dtype=int), (n,))
    if np.any((o < 0) | (o > 5)):
        raise ValueError("A ordem o deve estar entre 0 e 5.")
    return o


def espessuras_por_camada(t, o):
    """Reorganiza t em espessuras por camada (de dentro para fora).

    Retorna dois arrays (n, 3): radial e axial, e um array (n, 3) de rótulos de
    material ('c', 'a' ou 'p') por camada.
    """
    t, _ = _como_matriz(t)
    o = _como_ordens(o, len(t))
    idx = {m: i for i, m in enumerate(MATERIAIS)}
    rad = np.empty((len(t), 3))
    axi = np.empty((len(t), 3))
    mats = np.empty((len(t), 3), dtype="<U1")
    for j, (linha, oj) in enumerate(zip(t, o)):
        for k, m in enumerate(ORDENS[oj]):
            rad[j, k] = linha[idx[m]]
            axi[j, k] = linha[3 + idx[m]]
            mats[j, k] = m
    return rad, axi, mats


def caixas(t, o, dims0=None):
    """Dimensões externas (X_k, Y_k, Z_k), k = 0..3, para cada configuração.

    Retorna array (n, 4, 3) em cm; k = 0 é o contêiner.
    """
    if dims0 is None:
        dims0 = config.DIMENSOES_CONTEINER_CM
    rad, axi, _ = espessuras_por_camada(t, o)
    n = len(rad)
    out = np.empty((n, 4, 3))
    out[:, 0, :] = dims0
    for k in range(3):
        out[:, k + 1, 0] = out[:, k, 0] + 2.0 * axi[:, k]
        out[:, k + 1, 1] = out[:, k, 1] + 2.0 * rad[:, k]
        out[:, k + 1, 2] = out[:, k, 2] + 2.0 * rad[:, k]
    return out


def volumes_camadas_cm3(t, o, dims0=None):
    """Volume de material de cada camada (n, 3), em cm3."""
    cx = caixas(t, o, dims0)
    prod = np.prod(cx, axis=2)  # (n, 4)
    return np.diff(prod, axis=1)


def volume_total_m3(t, o=0, dims0=None):
    """Volume total de blindagem, em m3. Depende só de T_r e T_e (não da ordem)."""
    t, unico = _como_matriz(t)
    v = volumes_camadas_cm3(t, o, dims0).sum(axis=1) / 1e6
    return v[0] if unico else v


def massa_t(t, o, densidades=None, dims0=None):
    """Massa total do invólucro, em toneladas, pela caixa exata."""
    if densidades is None:
        densidades = config.DENSIDADES_G_CM3
    t, unico = _como_matriz(t)
    vols = volumes_camadas_cm3(t, o, dims0)
    _, _, mats = espessuras_por_camada(t, o)
    rho = np.vectorize(lambda m: densidades[m])(mats)
    m = (rho * vols).sum(axis=1) / 1e6  # g -> t
    return m[0] if unico else m


def massa_aproximada_area_espessura_t(t, o, densidades=None, dims0=None):
    """Aproximação 'área x espessura' (só para comparação; não é usada no estudo)."""
    if densidades is None:
        densidades = config.DENSIDADES_G_CM3
    t, unico = _como_matriz(t)
    cx = caixas(t, o, dims0)
    rad, axi, mats = espessuras_por_camada(t, o)
    rho = np.vectorize(lambda m: densidades[m])(mats)
    massa = np.zeros(len(t))
    for k in range(3):
        X, Y, Z = cx[:, k, 0], cx[:, k, 1], cx[:, k, 2]
        v = 2 * (Y * Z) * axi[:, k] + 2 * (X * Z) * rad[:, k] + 2 * (X * Y) * rad[:, k]
        massa += rho[:, k] * v
    m = massa / 1e6
    return m[0] if unico else m


def totais(t):
    """Espessuras totais (T_r, T_e), em cm."""
    t, unico = _como_matriz(t)
    tr = t[:, :3].sum(axis=1)
    te = t[:, 3:].sum(axis=1)
    return (tr[0], te[0]) if unico else (tr, te)


def envelope_maximo_cm(dims0=None, t_max=None):
    """Semidimensões externas do maior envelope admitido (todas as camadas no máximo)."""
    if dims0 is None:
        dims0 = config.DIMENSOES_CONTEINER_CM
    if t_max is None:
        t_max = config.ESPESSURA_MAX_CM
    T = 3 * t_max
    return (dims0[0] / 2 + T, dims0[1] / 2 + T, dims0[2] / 2 + T)
