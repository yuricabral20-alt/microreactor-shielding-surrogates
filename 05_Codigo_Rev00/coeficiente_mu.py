#!/usr/bin/env python3
"""Coeficiente de atenuação de fótons mu (1/cm) dos três materiais, calculado da
própria biblioteca de fótons do OpenMC (ENDF/B-VII.1), na energia escolhida.

Ajuda a fechar a pendência #9 do lado dos fótons, com números rastreáveis à
mesma biblioteca usada no transporte. A energia de referência é decisão da
equipe. Conferir pelo menos um valor contra o NIST XCOM antes de usar.

Uso (dentro do Docker):
    python3 coeficiente_mu.py --energia-MeV 1.0
"""
from __future__ import annotations

import argparse
import os
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev00 import config  # noqa: E402

N_A = 6.02214076e23
MT_TOTAL = (502, 504, 515, 517, 522)   # coerente, incoerente, pares (núcleo, elétron), fotoelétrico


def caminhos_foton(cross_sections):
    raiz = ET.parse(cross_sections).getroot()
    base = os.path.dirname(cross_sections)
    out = {}
    for lib in raiz.iter("library"):
        if lib.get("type") == "photon":
            out[lib.get("materials")] = os.path.join(base, lib.get("path"))
    return out


def mu_rho_elemento(caminho, elemento, E_eV):
    import openmc.data
    dado = openmc.data.IncidentPhoton.from_hdf5(caminho)
    mts = set(dado.reactions)
    usados = [mt for mt in MT_TOTAL if mt in mts]
    if 522 not in mts:  # fotoelétrico só por subcamadas
        usados += [mt for mt in mts if 534 <= mt <= 599]
    sigma_b = sum(float(dado.reactions[mt].xs(E_eV)) for mt in usados)
    return sigma_b * 1e-24 * N_A / openmc.data.atomic_weight(elemento), usados


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--energia-MeV", type=float, required=True)
    a = ap.parse_args()
    cs = os.environ["OPENMC_CROSS_SECTIONS"]
    fotons = caminhos_foton(cs)
    E = a.energia_MeV * 1e6
    cache = {}
    print(f"Energia de referência: {a.energia_MeV} MeV")
    for chave, comp in config.COMPOSICOES_WO.items():
        mu_rho = 0.0
        for el, w in comp.items():
            if el not in cache:
                cache[el] = mu_rho_elemento(fotons[el], el, E)
                print(f"   {el:2s} mu/rho = {cache[el][0]:.5e} cm2/g  (MT {cache[el][1]})")
            mu_rho += w * cache[el][0]
        mu = mu_rho * config.DENSIDADES_G_CM3[chave]
        print(f"{config.NOMES_MATERIAIS[chave]}: mu/rho = {mu_rho:.5e} cm2/g, mu = {mu:.5e} 1/cm")


if __name__ == "__main__":
    main()
