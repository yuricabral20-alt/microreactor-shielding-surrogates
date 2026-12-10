"""Leitura dos statepoints e conversão em taxa de dose (mSv/h).

Cadeia de unidades
------------------
tally de dose (fluxo x coeficiente)  : pSv cm3 por partícula da fonte
÷ volume da esfera (cm3)             : pSv por partícula da fonte
× S (partículas da fonte por s)      : pSv/s
× 3600 / 1e9                         : mSv/h

S depende da normalização (pendência #6). Como o estágio 1 é único, S é a
mesma constante para todas as configurações: a escolha desloca log10(D) por
uma constante e não altera a comparação entre representações, só a posição da
meta de 0,1 mSv/h na otimização. Por isso as três opções são gravadas:

  "P_Q"          S = P/Q                 (script original: 1 partícula = 1 fissão)
  "P_QF"         S = P/(Q F)             (F = fissões por nêutron da fonte ~ k/nu)
  "aquecimento"  S = P/(e H)             (recomendação do guia do OpenMC 0.15.3,
                                          H = aquecimento total em eV por fonte)

Incerteza: a soma n + gama usa sigma = sqrt(sigma_n^2 + sigma_g^2), que ignora a
covariância entre os dois tallies (os fótons de captura vêm dos mesmos
nêutrons). Limitação a declarar.
"""
from __future__ import annotations

import glob
import json
import math
import os

import numpy as np

from . import config

EV_J = 1.602176634e-19
VOLUME_DETECTOR_CM3 = 4.0 / 3.0 * math.pi * config.RAIO_DETECTOR_CM ** 3
DETS = ("det_r", "det_e")
PARTS = ("n", "g")


def statepoint_final(pasta):
    sps = sorted(glob.glob(os.path.join(pasta, "statepoint.*.h5")),
                 key=lambda p: int(p.split(".")[-2]))
    if not sps:
        raise FileNotFoundError(f"Nenhum statepoint em {pasta}")
    return sps[-1]


def _media_dp(sp, nome):
    t = sp.get_tally(name=nome)
    return float(np.ravel(t.mean)[0]), float(np.ravel(t.std_dev)[0])


def ler_doses_por_fonte(sp):
    """Dose por partícula da fonte (pSv), por detector e partícula."""
    out = {}
    for d in DETS:
        for p in PARTS:
            m, s = _media_dp(sp, f"dose_{d}_{p}")
            out[f"{d}_{p}"] = (m / VOLUME_DETECTOR_CM3, s / VOLUME_DETECTOR_CM3)
    return out


def ler_normalizacao(sp):
    """Fissões, nu-fissões, kappa-fissão (eV) e aquecimento (eV) por nêutron da fonte."""
    t = sp.get_tally(name="normalizacao_nucleo")
    vals = {}
    for sc in ("fission", "nu-fission", "kappa-fission"):
        m = t.get_values(scores=[sc], value="mean")
        s = t.get_values(scores=[sc], value="std_dev")
        vals[sc] = (float(np.ravel(m)[0]), float(np.ravel(s)[0]))
    vals["heating"] = _media_dp(sp, "aquecimento_total")
    return vals


def fatores_fonte(norm, potencia_w=config.POTENCIA_W, q_j=config.Q_J_POR_FISSAO):
    """Partículas da fonte por segundo, nas três normalizações."""
    F = norm["fission"][0]
    H = norm["heating"][0]
    return {
        "P_Q": potencia_w / q_j,
        "P_QF": potencia_w / (q_j * F),
        "aquecimento": potencia_w / (EV_J * H),
    }


def ler_fonte_superficie(pasta_estagio1, sp):
    """Sítios gravados por nêutron do estágio 1 e verificação de truncamento."""
    import h5py
    arq = os.path.join(pasta_estagio1, "surface_source.h5")
    with h5py.File(arq, "r") as f:
        banco = f["source_bank"]
        w = np.asarray(banco["wgt"])
        tipo = np.asarray(banco["particle"])
    n_hist = sp.n_particles * (sp.n_batches - sp.n_inactive)
    info = {
        "n_sitios": int(w.size),
        "n_historias_ativas_estagio1": int(n_hist),
        "sitios_por_fonte": w.size / n_hist,
        "peso_por_fonte": float(w.sum()) / n_hist,
        "peso_min": float(w.min()), "peso_max": float(w.max()),
        "fracao_fotons": float(np.mean(tipo == 1)),
    }
    # Os pesos dos sítios não são todos 1 (fótons secundários herdam pesos
    # diferentes). Conferido no código-fonte do OpenMC 0.15.3 (11/11/2026): o
    # FileSource sorteia os sítios com probabilidade uniforme e preserva o peso
    # (Particle::from_source faz wgt = site.wgt), e a normalização do tally em
    # fonte fixa divide pelo número de partículas da fonte. Logo, a dose por
    # nêutron do estágio 1 é a do estágio 2 vezes sitios_por_fonte, com
    # quaisquer pesos. razoes_coincidem é só informativo.
    info["razoes_coincidem"] = bool(math.isclose(info["sitios_por_fonte"],
                                                 info["peso_por_fonte"], rel_tol=1e-6))
    return info


def doses_mSv_h(dose_fonte, S, fator_superficie=1.0):
    """Converte para mSv/h e soma n + gama por detector (nunca entre detectores)."""
    out = {}
    k = S * fator_superficie * 3600.0 / 1e9
    for d in DETS:
        mn, sn = dose_fonte[f"{d}_n"]
        mg, sg = dose_fonte[f"{d}_g"]
        tot = mn + mg
        dp = math.sqrt(sn ** 2 + sg ** 2)
        out[d] = {
            "n_mSv_h": mn * k, "g_mSv_h": mg * k,
            "total_mSv_h": tot * k, "dp_mSv_h": dp * k,
            "rsd": dp / tot if tot > 0 else float("nan"),
            "rsd_n": sn / mn if mn > 0 else float("nan"),
            "rsd_g": sg / mg if mg > 0 else float("nan"),
            "log10": math.log10(tot * k) if tot > 0 else float("nan"),
            "dp_log10": dp / (tot * math.log(10)) if tot > 0 else float("nan"),
        }
    return out


def resumo_estagio1(pasta):
    """Lê o estágio 1 e grava estagio1_resumo.json (k, normalizações, fonte)."""
    import openmc
    sp = openmc.StatePoint(statepoint_final(pasta))
    norm = ler_normalizacao(sp)
    res = {
        "k_eff": float(sp.keff.nominal_value), "k_eff_dp": float(sp.keff.std_dev),
        "entropia": [float(x) for x in np.ravel(sp.entropy)],
        "normalizacao_por_fonte": norm,
        "S_por_s": fatores_fonte(norm),
        "fonte_superficie": ler_fonte_superficie(pasta, sp),
    }
    res["nu_medio"] = norm["nu-fission"][0] / norm["fission"][0]
    sp.close()
    with open(os.path.join(pasta, "estagio1_resumo.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res


def resultado_configuracao(pasta_run, modo, pasta_estagio1=None):
    """Doses de uma configuração nas três normalizações."""
    import openmc
    sp = openmc.StatePoint(statepoint_final(pasta_run))
    dose_fonte = ler_doses_por_fonte(sp)
    res = {"modo": modo, "lotes_executados": int(sp.n_batches),
           "particulas_por_lote": int(sp.n_particles)}
    if modo == "acoplado":
        norm = ler_normalizacao(sp)
        S = fatores_fonte(norm)
        fator = 1.0
        res["k_eff"] = float(sp.keff.nominal_value)
    else:
        with open(os.path.join(pasta_estagio1, "estagio1_resumo.json"), encoding="utf-8") as f:
            e1 = json.load(f)
        S = e1["S_por_s"]
        fator = e1["fonte_superficie"]["sitios_por_fonte"]
    try:
        res["tempo_s"] = float(sp.runtime["total"])
    except Exception:
        res["tempo_s"] = float("nan")
    sp.close()
    res["doses"] = {nome: doses_mSv_h(dose_fonte, s, fator) for nome, s in S.items()}
    with open(os.path.join(pasta_run, "resultado.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res
