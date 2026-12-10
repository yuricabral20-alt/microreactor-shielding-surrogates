"""As três representações de entrada (resumo expandido, Tabela 3 e Eq. 7).

(i)   bruta     : 6 espessuras normalizadas                                  -> 6
(ii)  controle  : 6 espessuras + 6 quadrados + 3 produtos radial x axial     -> 15
                  do mesmo material
(iii) fisica    : 6 espessuras + 4 frações de espessura (aço e PEB, por      -> 15
                  direção) + massa total (caixa exata) + 4 espessuras ópticas

A variável categórica o (ordem) é tratada à parte pelo modelo (one-hot no GP,
categoria nativa no CatBoost), igual para as três representações.

Blocos da ablação (E3), sobre as nove colunas que a representação física
acrescenta às espessuras (definição a confirmar com a equipe):
  "geometria" = massa M; "material" = 4 frações; "transporte" = 4 espessuras ópticas.

Os coeficientes Sigma_rem,i e mu_i (pendência #9) vêm de coeficientes.json, que
exige a fonte de cada número. Nenhum coeficiente está preenchido de antemão.
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import config, geometria

ARQ_COEFICIENTES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "coeficientes.json")

NOMES = {
    "bruta": [f"{c}_n" for c in geometria.COLUNAS_T],
    "controle": ([f"{c}_n" for c in geometria.COLUNAS_T]
                 + [f"{c}_n2" for c in geometria.COLUNAS_T]
                 + ["c_r*c_e", "a_r*a_e", "p_r*p_e"]),
    "fisica": ([f"{c}_n" for c in geometria.COLUNAS_T]
               + ["f_a_r", "f_p_r", "f_a_e", "f_p_e", "massa_t",
                  "tau_n_r", "tau_n_e", "tau_g_r", "tau_g_e"]),
}
BLOCOS_ABLACAO = {
    "geometria": ["massa_t"],
    "material": ["f_a_r", "f_p_r", "f_a_e", "f_p_e"],
    "transporte": ["tau_n_r", "tau_n_e", "tau_g_r", "tau_g_e"],
}


def carregar_coeficientes(arquivo=ARQ_COEFICIENTES):
    """Lê Sigma_rem (1/cm) e mu (1/cm) por material; recusa valores sem fonte."""
    with open(arquivo, encoding="utf-8") as f:
        d = json.load(f)
    coef = {}
    for chave in ("sigma_rem_cm-1", "mu_cm-1"):
        bloco = d[chave]
        if not bloco.get("fonte"):
            raise ValueError(f"{chave}: falta a fonte dos coeficientes (pendência #9).")
        vals = {m: bloco["valores"].get(m) for m in "cap"}
        if any(v is None for v in vals.values()):
            raise ValueError(f"{chave}: coeficientes não preenchidos (pendência #9).")
        coef[chave] = np.array([vals[m] for m in "cap"], dtype=float)
    return coef


def _normaliza(t):
    lo, hi = config.ESPESSURA_MIN_CM, config.ESPESSURA_MAX_CM
    return (np.asarray(t, dtype=float) - lo) / (hi - lo)


def representacao(t, o, nome, coef=None):
    """Matriz de atributos contínuos (n, k) da representação pedida.

    'fisica' exige coef = {'sigma_rem_cm-1': (3,), 'mu_cm-1': (3,)} na ordem (c, a, p).
    Nenhum atributo usa a dose (sem contaminação pelo alvo).
    """
    t = np.atleast_2d(np.asarray(t, dtype=float))
    o = np.broadcast_to(np.asarray(o, dtype=int), (len(t),))
    tn = _normaliza(t)
    if nome == "bruta":
        return tn
    if nome == "controle":
        prod = tn[:, :3] * tn[:, 3:]
        return np.hstack([tn, tn ** 2, prod])
    if nome == "fisica":
        if coef is None:
            coef = carregar_coeficientes()
        Tr = t[:, :3].sum(axis=1, keepdims=True)
        Te = t[:, 3:].sum(axis=1, keepdims=True)
        fr = t[:, 1:3] / Tr            # aço e PEB, radial
        fe = t[:, 4:6] / Te            # aço e PEB, axial
        m = geometria.massa_t(t, o).reshape(-1, 1)
        sr, mu = coef["sigma_rem_cm-1"], coef["mu_cm-1"]
        tau = np.column_stack([t[:, :3] @ sr, t[:, 3:] @ sr, t[:, :3] @ mu, t[:, 3:] @ mu])
        return np.hstack([tn, fr, fe, m, tau])
    raise ValueError(nome)


def remover_bloco(X, nome_bloco):
    """Remove da representação física as colunas de um bloco (ablação)."""
    cols = BLOCOS_ABLACAO[nome_bloco]
    manter = [i for i, n in enumerate(NOMES["fisica"]) if n not in cols]
    return X[:, manter]
