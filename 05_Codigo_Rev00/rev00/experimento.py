"""Experimentos E1 (representações), E2 (curvas 25/50/100/200) e E3 (ablação).

Proteção do conjunto de teste: avaliacao="validacao" usa apenas o
desenvolvimento (pontos do desenvolvimento fora do subconjunto de treino) e pode
ser repetida à vontade no piloto. avaliacao="teste" usa as 80 configurações
reservadas, grava um arquivo-trava com data e hora e se recusa a rodar de novo
sem forcar=True. Nada é ajustado depois dessa execução.
"""
from __future__ import annotations

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

from . import atributos, geometria
from .modelos import CatBoostDose, GPDose, metricas

DETS = ("det_r", "det_e")


def carregar_base(doe_csv, resultados_csv, normalizacao="P_QF"):
    """Junta o DOE com os resultados da campanha (saída de rodar.py tabela)."""
    doe = pd.read_csv(doe_csv)
    res = pd.read_csv(resultados_csv)
    cols = {"id": "id"}
    for d in DETS:
        cols[f"{d}_log10_{normalizacao}"] = f"y_{d}"
        cols[f"{d}_dp_log10_{normalizacao}"] = f"sy_{d}"
    res = res[list(cols)].rename(columns=cols)
    base = doe.merge(res, on="id", how="inner").sort_values("id").reset_index(drop=True)
    # Configurações sem contribuição em algum detector (dose nula dentro do teto
    # de tempo) ficam de fora; o número excluído deve ser reportado no artigo.
    ok = np.isfinite(base[[f"y_{d}" for d in DETS] + [f"sy_{d}" for d in DETS]]).all(axis=1)
    base.attrs["excluidas"] = base.loc[~ok, "id"].tolist()
    return base[ok].reset_index(drop=True)


def _fabrica(nome_modelo, semente, opcoes):
    if nome_modelo == "gp":
        return GPDose(semente=semente, **opcoes.get("gp", {}))
    return CatBoostDose(semente=semente, **opcoes.get("catboost", {}))


def _trava(pasta):
    return os.path.join(pasta, "TESTE_RESERVADO_USADO.json")


def rodar(base, sequencias, coef, pasta_saida, avaliacao="validacao", forcar=False,
          modelos=("gp", "catboost"), dets=DETS, reprs=("bruta", "controle", "fisica"),
          tamanhos=(25, 50, 100, 200), ablacao=True, opcoes=None, rotulo=""):
    """Treina todas as combinações e grava metricas.csv. Retorna o DataFrame."""
    opcoes = opcoes or {}
    os.makedirs(pasta_saida, exist_ok=True)
    if avaliacao == "teste":
        if os.path.exists(_trava(pasta_saida)) and not forcar:
            raise RuntimeError("O conjunto de teste já foi usado (ver TESTE_RESERVADO_USADO.json).")
        with open(_trava(pasta_saida), "w", encoding="utf-8") as f:
            json.dump({"usado_em": datetime.now().isoformat(timespec="seconds"),
                       "rotulo": rotulo}, f)

    t_all = base[list(geometria.COLUNAS_T)].to_numpy()
    o_all = base["ordem"].to_numpy()
    ids = base["id"].to_numpy()
    pos = {int(i): k for k, i in enumerate(ids)}
    dev = base["conjunto"].to_numpy() == "desenv"
    tes = base["conjunto"].to_numpy() == "teste"

    X = {r: atributos.representacao(t_all, o_all, r, coef if r == "fisica" else None) for r in reprs}
    if ablacao and "fisica" in reprs:
        for b in atributos.BLOCOS_ABLACAO:
            X[f"fisica_sem_{b}"] = atributos.remover_bloco(X["fisica"], b)

    linhas = []
    for n in tamanhos:
        n_seq = 1 if n >= dev.sum() else len(sequencias)
        for s in range(n_seq):
            # ids ausentes (excluídos ou ainda não calculados) são pulados, e a
            # sequência avança até completar n pontos, preservando o aninhamento
            disp = [pos[int(i)] for i in sequencias[s] if int(i) in pos]
            if n >= dev.sum():
                tr = np.array(disp)          # "conjunto completo": todos os disponíveis
            elif len(disp) < n:
                continue
            else:
                tr = np.array(disp[:n])
            if avaliacao == "teste":
                ev = np.flatnonzero(tes)
            else:
                ev = np.setdiff1d(np.flatnonzero(dev), tr)
                if len(ev) == 0:
                    continue
            for d in dets:
                y, sy = base[f"y_{d}"].to_numpy(), base[f"sy_{d}"].to_numpy()
                for nm in modelos:
                    semente = 1000 * (s + 1) + n  # igual para todas as representações
                    for r, Xr in X.items():
                        mod = _fabrica(nm, semente, opcoes).fit(Xr[tr], o_all[tr], y[tr], sy[tr])
                        p_ev = mod.predict(Xr[ev], o_all[ev])
                        met_ev = metricas(y[ev], p_ev)
                        # sensibilidade (exploratória): só pontos de validação com RSD <= 20 %
                        k = sy[ev] <= 0.2 / np.log(10)
                        rmse_rsd20 = float(np.sqrt(np.mean((p_ev[k] - y[ev][k]) ** 2))) if k.sum() > 2 else float("nan")
                        met_tr = metricas(y[tr], mod.predict(Xr[tr], o_all[tr]))
                        linhas.append({"avaliacao": avaliacao, "n": n, "seq": s + 1, "det": d,
                                       "modelo": nm, "repr": r, "n_atributos": Xr.shape[1],
                                       **met_ev, "rmse_rsd20": rmse_rsd20, "n_ev_rsd20": int(k.sum()),
                                       "rmse_treino": met_tr["rmse"],
                                       "lacuna_sobreajuste": met_ev["rmse"] - met_tr["rmse"],
                                       "piso_ruido_log10": float(np.sqrt(np.mean(sy[ev] ** 2)))})
    df = pd.DataFrame(linhas)
    df.to_csv(os.path.join(pasta_saida, f"metricas_{avaliacao}{rotulo}.csv"), index=False)
    return df
