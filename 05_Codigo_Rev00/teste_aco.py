#!/usr/bin/env python3
"""Testes de mecanismo: por que o aço na camada interna deixa a dose alta?

Hipótese: nêutrons termalizados nas camadas externas voltam ao aço e são
capturados no ferro, que emite gamas de ~7,6 MeV pouco atenuados pelo concreto
e pelo PEB de fora.

Casos (configurações de desenvolvimento, mesmas espessuras da campanha):
  A  id 49  a-c-p  aço 1008 normal
  B  id 49  a-c-p  aço com 2 % em massa de boro natural (teste de mecanismo)
  C  id 71  a-p-c  aço 1008 normal
  D  id 87  c-a-p  aço 1008 normal (contraste: aço no meio)

Tallies extras (além dos da campanha):
  - espectro de fótons no detector radial com grupos de 0,1 MeV de 5 a 10 MeV;
  - capturas (n,gamma) por camada, separadas por nuclídeo (Fe56, Fe54, H1, total);
  - perfil das capturas (n,gamma) em Fe56 e H1 ao longo de y, na parede radial,
    em fatias de 2 cm, numa faixa de 90 x 80 cm em frente ao detector radial.

Semente diferente da campanha (independente). Número de lotes = o da campanha
(cerca de 15 min por caso em 28 threads). Retomável: pula caso já feito.

Uso (dentro do contêiner): python3 teste_aco.py --threads 28
"""
import argparse
import copy
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rodar  # noqa: E402
from rev00 import config, geometria, modelo_openmc as mo, posprocessamento as pp  # noqa: E402

BASE = "/work/03_OpenMC/trabalho/rev00"
CASOS = [("A_id049_acp", 49, False), ("B_id049_acp_aco_borado", 49, True),
         ("C_id071_apc", 71, False), ("D_id087_cap", 87, False)]
BORO_WO = 0.02


def tallies_extras(geo, t, o):
    import openmc
    out = []
    # espectro fino de fótons no detector radial
    bordas = np.concatenate([np.logspace(3, np.log10(5.0e6), 60)[:-1],
                             np.arange(5.0e6, 10.0e6 + 1, 1.0e5), [2.0e7]])
    esp = openmc.Tally(name="espectro_fino_det_r_g")
    esp.filters = [openmc.CellFilter([geo.celulas["det_r"]]),
                   openmc.ParticleFilter(["photon"]), openmc.EnergyFilter(bordas)]
    esp.scores = ["flux"]
    out.append(esp)
    # capturas por camada e nuclídeo
    cam = openmc.Tally(name="capturas_camadas")
    cam.filters = [openmc.CellFilter([geo.celulas[f"camada{k}"] for k in (1, 2, 3)])]
    cam.nuclides = ["Fe56", "Fe54", "H1", "total"]
    cam.scores = ["(n,gamma)"]
    out.append(cam)
    # perfil em y na parede radial
    rad, _, _ = geometria.espessuras_por_camada(np.asarray(t, float), o)
    y0 = config.CONTEINER_SEMI_CM[1]
    y3 = y0 + float(np.sum(rad[0]))
    m = openmc.RegularMesh()
    m.lower_left = (150.0, y0, -60.0)
    m.upper_right = (240.0, y3, 20.0)
    m.dimension = (1, int(np.ceil((y3 - y0) / 2.0)), 1)
    perf = openmc.Tally(name="perfil_capturas_y")
    perf.filters = [openmc.MeshFilter(m)]
    perf.nuclides = ["Fe56", "H1"]
    perf.scores = ["(n,gamma)"]
    out.append(perf)
    return out


def aco_borado():
    """Troca a composição do aço por 98 % aço 1008 + 2 % boro natural (em massa)."""
    comp = {el: w * (1.0 - BORO_WO) for el, w in config.COMPOSICOES_WO["a"].items()}
    comp["B"] = comp.get("B", 0.0) + BORO_WO
    config.COMPOSICOES_WO["a"] = comp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--rapido", action="store_true",
                   help="teste de software: 2 casos, 3 lotes de 2000 partículas, pasta separada")
    p.add_argument("--doe", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                 "doe", "doe_rev00.csv"))
    a = p.parse_args()
    bib = mo.nuclideos_da_biblioteca()
    fonte = os.path.join(BASE, "estagio1", "surface_source.h5")
    original = copy.deepcopy(config.COMPOSICOES_WO["a"])
    casos = CASOS[:2] if a.rapido else CASOS
    raiz = "teste_aco_rapido" if a.rapido else "teste_aco"
    for nome, i, borado in casos:
        pasta = os.path.join(BASE, raiz, nome)
        if os.path.isfile(os.path.join(pasta, "resultado.json")):
            print(f"{nome}: já feito, pulando", flush=True)
            continue
        config.COMPOSICOES_WO["a"] = copy.deepcopy(original)
        if borado:
            aco_borado()
        t, o, _ = rodar.ler_config(a.doe, i)
        rc = os.path.join(BASE, "campanha", f"run_{i:03d}", "producao")
        arq = os.path.join(rc, "resultado_campanha.json")
        if not os.path.exists(arq):
            arq = os.path.join(rc, "resultado.json")
        lotes = 3 if a.rapido else json.load(open(arq))["lotes_executados"]
        m, geo = mo.modelo_estagio2(t, o, bib, fonte, particulas=2000 if a.rapido else 20000,
                                    lotes=lotes,
                                    semente=90000 + i)
        m.tallies.extend(tallies_extras(geo, t, o))
        print(f"{nome}: id {i}, ordem {geometria.NOMES_ORDENS[o]}, {lotes} lotes, "
              f"aço borado={borado}", flush=True)
        dt = rodar.executar(m, pasta, a.threads)
        res = pp.resultado_configuracao(pasta, "dois_estagios", os.path.join(BASE, "estagio1"))
        res.update({"caso": nome, "id": i, "aco_borado": borado, "tempo_s": dt})
        with open(os.path.join(pasta, "resultado.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        for d in ("det_r", "det_e"):
            x = res["doses"]["P_QF"][d]
            print(f"  {d}: {x['total_mSv_h']:.3e} mSv/h, RSD {100 * x['rsd']:.1f}%", flush=True)
    config.COMPOSICOES_WO["a"] = original
    print("=== testes do aço concluídos", flush=True)


if __name__ == "__main__":
    main()
