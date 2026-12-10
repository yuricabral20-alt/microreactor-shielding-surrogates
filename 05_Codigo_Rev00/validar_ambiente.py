#!/usr/bin/env python3
"""Validação do modelo Rev.00 no Docker, em etapas curtas (cerca de 10–20 min no total).

Este código foi escrito sem acesso a um OpenMC funcionando (o ambiente onde foi
escrito não permitia instalá-lo). Esta validação é a primeira execução real.
Cada etapa imprime [OK] ou [FALHOU] e o resumo final deve ser colado de volta
na conversa.

Uso, dentro do contêiner:
    export OPENMC_CROSS_SECTIONS=/work/03_OpenMC/dados_nucleares/endfb71/cross_sections.xml
    cd /work/05_Codigo_Rev00
    python3 validar_ambiente.py --threads 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RESUMO = []


def etapa(nome):
    def deco(f):
        def g(*args, **kw):
            print(f"\n=== {nome} ===", flush=True)
            t0 = time.time()
            try:
                info = f(*args, **kw)
                RESUMO.append(f"[OK]      {nome} ({time.time() - t0:.0f} s) {info or ''}")
                return True
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                RESUMO.append(f"[FALHOU]  {nome}: {type(e).__name__}: {e}")
                return False
        return g
    return deco


@etapa("1. Versão do OpenMC e biblioteca")
def e1():
    import openmc
    from rev00 import modelo_openmc as mo
    bib = mo.nuclideos_da_biblioteca()
    faltam = [n for n in ("C0", "B10", "B11", "Mn55", "P31", "S32", "Fe56", "Si28") if n not in bib]
    if faltam:
        raise RuntimeError(f"faltam nuclídeos: {faltam}")
    if openmc.__version__ != "0.15.3":
        print(f"AVISO: versão {openmc.__version__}, o ambiente fixado é 0.15.3")
    return f"OpenMC {openmc.__version__}, {len(bib)} nuclídeos de nêutron"


@etapa("2. Materiais contra o PNNL-15870 (densidade atômica total)")
def e2():
    from rev00 import config, modelo_openmc as mo
    bib = mo.nuclideos_da_biblioteca()
    txt = []
    for k in "cap":
        m = mo.material_blindagem(k, bib)
        dens = m.get_nuclide_atom_densities()
        tot = float(sum(dens.values()))
        ref = config.DENSIDADE_ATOMICA_PNNL[k]
        desvio = 100 * (tot / ref - 1)
        print(f"{config.NOMES_MATERIAIS[k]}: {tot:.4e} at/b-cm (PNNL {ref:.4e}), desvio {desvio:+.2f}%")
        print("   nuclídeos:", ", ".join(sorted(dens)))
        if abs(desvio) > 0.5:
            raise RuntimeError(f"{k}: desvio de {desvio:.2f}% na densidade atômica")
        txt.append(f"{k} {desvio:+.2f}%")
    return "; ".join(txt)


@etapa("3. Montagem e exportação do XML (6 ordens, extremos da faixa)")
def e3(pasta):
    from rev00 import modelo_openmc as mo
    bib = mo.nuclideos_da_biblioteca()
    for o in range(6):
        for tv in (23.0, 67.0):
            model, _ = mo.modelo_autovalor(np.full(6, tv), o, bib, particulas=1000, lotes=3, inativos=1)
            d = os.path.join(pasta, f"xml_o{o}_t{int(tv)}")
            os.makedirs(d, exist_ok=True)
            model.export_to_xml(directory=d)
    return "12 modelos exportados"


@etapa("4. Desenhos da geometria (PNG)")
def e4(pasta):
    from rev00 import modelo_openmc as mo
    bib = mo.nuclideos_da_biblioteca()
    t = np.array([30, 40, 60, 25, 45, 67.0])
    model, _ = mo.modelo_autovalor(t, 3, bib, particulas=1000, lotes=3, inativos=1)
    vistas = {"xy": ((100, 0, -19.5), (2000, 1000)), "yz": ((195, 0, 0), (1000, 800)),
              "xz": ((100, 0, 0), (2000, 800))}
    for base, (orig, larg) in vistas.items():
        ax = model.geometry.plot(basis=base, origin=orig, width=larg, pixels=(800, 400),
                                 color_by="material")
        ax.figure.savefig(os.path.join(pasta, f"geometria_{base}.png"), dpi=150)
    return "geometria_xy/yz/xz.png gravados"


@etapa("5. Busca de sobreposição de células (openmc -g, poucas partículas)")
def e5(pasta, threads):
    from rev00 import modelo_openmc as mo
    from rodar import executar
    bib = mo.nuclideos_da_biblioteca()
    t = np.array([67, 23, 45, 23, 67, 45.0])
    model, _ = mo.modelo_autovalor(t, 5, bib, particulas=2000, lotes=4, inativos=2)
    p = os.path.join(pasta, "debug_geometria")
    dt = executar(model, p, threads, debug=True)
    log = open(os.path.join(p, "openmc.log")).read().lower()
    # O OpenMC para com erro fatal se achar sobreposição; o título do resumo de
    # verificação contém "overlap" e não indica problema.
    if "overlapping cells" in log or "could not be located" in log or "lost particles" in log:
        raise RuntimeError("sobreposição ou partícula perdida; ver openmc.log")
    return f"{dt:.0f} s, sem sobreposição nem partículas perdidas (região do reator)"


@etapa("6. Estágio 1 curto (autovalor + fonte de superfície)")
def e6(pasta, threads):
    from rev00 import modelo_openmc as mo, posprocessamento as pp
    from rodar import executar
    bib = mo.nuclideos_da_biblioteca()
    model, _ = mo.modelo_autovalor(np.full(6, 45.0), 0, bib, particulas=5000, lotes=15,
                                   inativos=5, semente=1, gravar_fonte_superficie=True,
                                   max_sitios=2_000_000)
    p = os.path.join(pasta, "estagio1_curto")
    dt = executar(model, p, threads)
    r = pp.resumo_estagio1(p)
    fs = r["fonte_superficie"]
    print(json.dumps({k: v for k, v in r.items() if k != "entropia"}, indent=2))
    if fs["n_sitios"] == 0:
        raise RuntimeError("nenhum sítio gravado na fonte de superfície")
    S = r["S_por_s"]
    return (f"{dt:.0f} s, k={r['k_eff']:.4f}, nu={r['nu_medio']:.3f}, "
            f"{fs['sitios_por_fonte']:.3f} sítios/nêutron, fótons {fs['fracao_fotons']:.2f}; "
            f"P/(QF)/aquecimento = {S['P_QF'] / S['aquecimento']:.3f}")


@etapa("7. Estágio 2 curto (janelas analíticas + controle de RSD, com busca de sobreposição)")
def e7(pasta, threads):
    import subprocess
    from rev00 import modelo_openmc as mo, posprocessamento as pp
    from rodar import executar, rsd_total
    bib = mo.nuclideos_da_biblioteca()
    e1 = os.path.join(os.path.abspath(pasta), "estagio1_curto")
    # blindagem fina (75 cm) para que a contagem nos detectores seja quase certa
    t = np.full(6, 25.0)
    m, _ = mo.modelo_estagio2(t, 1, bib, os.path.join(e1, "surface_source.h5"),
                              particulas=5000, lotes=20, semente=3)
    p = os.path.join(pasta, "estagio2_curto")
    dt = executar(m, p, threads, debug=True)
    log = open(os.path.join(p, "openmc.log")).read().lower()
    if "overlapping cells" in log or "could not be located" in log or "lost particles" in log:
        raise RuntimeError("sobreposição ou partícula perdida no estágio 2; ver openmc.log")
    rsd, lotes = rsd_total(p)
    r = pp.resultado_configuracao(p, "dois_estagios", e1)
    d = r["doses"]["P_QF"]
    if not (d["det_r"]["total_mSv_h"] > 0 or d["det_e"]["total_mSv_h"] > 0):
        raise RuntimeError("nenhuma contribuição nos detectores: janelas não funcionaram")
    return (f"{dt:.0f} s; D_r {d['det_r']['total_mSv_h']:.2e} (RSD {rsd['det_r']:.2f}), "
            f"D_e {d['det_e']['total_mSv_h']:.2e} (RSD {rsd['det_e']:.2f}) mSv/h — números de teste")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--pasta", default=None)
    a = ap.parse_args()
    pasta = a.pasta or f"/work/03_OpenMC/trabalho/rev00/validacao_{datetime.now():%Y%m%d_%H%M}"
    os.makedirs(pasta, exist_ok=True)
    print("Pasta da validação:", pasta)
    e1()
    e2()
    e3(pasta)
    e4(pasta)
    e5(pasta, a.threads)
    if e6(pasta, a.threads):
        e7(pasta, a.threads)
    print("\n" + "=" * 72 + "\nRESUMO (cole isto na conversa)\n" + "=" * 72)
    for linha in RESUMO:
        print(linha)
    with open(os.path.join(pasta, "RESUMO.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(RESUMO) + "\n")


if __name__ == "__main__":
    main()
