#!/usr/bin/env python3
"""Executor das simulações do Rev.00 (rodar DENTRO do contêiner Docker).

Antes de qualquer comando:
    export OPENMC_CROSS_SECTIONS=/work/03_OpenMC/dados_nucleares/endfb71/cross_sections.xml
    cd /work/05_Codigo_Rev00

Comandos (exemplos com números pequenos; os de produção dependem do piloto):

  Estágio 1, uma vez só (blindagem de referência no meio da faixa):
    python3 rodar.py estagio1 --saida /work/03_OpenMC/trabalho/rev00/estagio1 \
        --particulas 100000 --lotes 300 --inativos 200 --threads 16

  Estágio 2, uma configuração do DOE:
    python3 rodar.py estagio2 --doe doe/doe_rev00.csv --id 1 \
        --estagio1 /work/03_OpenMC/trabalho/rev00/estagio1 \
        --saida /work/03_OpenMC/trabalho/rev00/campanha --threads 16

  Modo acoplado (autovalor por configuração, como no script original):
    python3 rodar.py acoplado --doe doe/doe_rev00.csv --id 1 \
        --saida /work/03_OpenMC/trabalho/rev00/acoplado --threads 16

  Juntar os resultados num CSV:
    python3 rodar.py tabela --saida /work/03_OpenMC/trabalho/rev00/campanha
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev00 import config, geometria, modelo_openmc as mo, posprocessamento as pp  # noqa: E402


def executar(model, pasta, threads, debug=False):
    """Exporta o XML e roda o executável openmc nessa pasta (log em openmc.log)."""
    os.makedirs(pasta, exist_ok=True)
    for velho in glob.glob(os.path.join(pasta, "statepoint.*.h5")):
        os.remove(velho)
    model.export_to_xml(directory=pasta)
    cmd = ["openmc", "-s", str(int(threads))] + (["-g"] if debug else [])
    t0 = time.time()
    with open(os.path.join(pasta, "openmc.log"), "w") as log:
        rc = subprocess.run(cmd, cwd=pasta, stdout=log, stderr=subprocess.STDOUT).returncode
    dt = time.time() - t0
    if rc != 0:
        raise RuntimeError(f"openmc terminou com código {rc}; veja {pasta}/openmc.log")
    return dt


def ler_config(doe, i):
    with open(doe, newline="", encoding="utf-8") as f:
        for linha in csv.DictReader(f):
            if int(linha["id"]) == i:
                t = np.array([float(linha[c]) for c in geometria.COLUNAS_T])
                return t, int(linha["ordem"]), linha
    raise KeyError(f"id {i} não está em {doe}")


def cmd_estagio1(a):
    bib = mo.nuclideos_da_biblioteca()
    t_ref = np.full(6, a.t_ref)
    model, _ = mo.modelo_autovalor(t_ref, a.o_ref, bib, particulas=a.particulas,
                                   lotes=a.lotes, inativos=a.inativos, semente=a.semente,
                                   gravar_fonte_superficie=True, max_sitios=a.max_sitios)
    dt = executar(model, a.saida, a.threads)
    res = pp.resumo_estagio1(a.saida)
    fs = res["fonte_superficie"]
    print(f"Estágio 1 concluído em {dt:.0f} s. k = {res['k_eff']:.5f} ± {res['k_eff_dp']:.5f}")
    print(f"Sítios gravados: {fs['n_sitios']} ({fs['sitios_por_fonte']:.4f} por nêutron), "
          f"fração de fótons {fs['fracao_fotons']:.3f}")
    if fs["n_sitios"] >= a.max_sitios:
        print("ATENÇÃO: o banco encheu (max_sitios). A normalização fica errada; "
              "aumente --max-sitios e rode de novo.")
    print("Normalizações (partículas da fonte por s):", res["S_por_s"])


def continuar(pasta, threads, lotes_novos):
    """Continua uma rodada de fonte fixa a partir do último statepoint (openmc -r)."""
    sp = pp.statepoint_final(pasta)
    xml = os.path.join(pasta, "settings.xml")
    with open(xml, encoding="utf-8") as f:
        txt = f.read()
    import re
    txt = re.sub(r"<batches>\d+</batches>", f"<batches>{int(lotes_novos)}</batches>", txt)
    with open(xml, "w", encoding="utf-8") as f:
        f.write(txt)
    t0 = time.time()
    with open(os.path.join(pasta, "openmc.log"), "a") as log:
        rc = subprocess.run(["openmc", "-s", str(int(threads)), "-r", os.path.basename(sp)],
                            cwd=pasta, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise RuntimeError(f"openmc -r terminou com código {rc}; veja {pasta}/openmc.log")
    return time.time() - t0


def rsd_total(pasta):
    """RSD da dose total (n + gama) por detector, a partir do último statepoint."""
    import openmc
    sp = openmc.StatePoint(pp.statepoint_final(pasta))
    d = pp.ler_doses_por_fonte(sp)
    lotes = int(sp.n_batches)
    sp.close()
    out = {}
    for det in pp.DETS:
        m = d[f"{det}_n"][0] + d[f"{det}_g"][0]
        s = (d[f"{det}_n"][1] ** 2 + d[f"{det}_g"][1] ** 2) ** 0.5
        out[det] = s / m if m > 0 else float("inf")
    return out, lotes


def cmd_estagio2(a):
    """Fonte fixa com janelas de peso e parada pelo RSD da dose total.

    Teto de tempo: se a meta de RSD não vier em --tempo-max segundos, o ponto
    entra com o RSD atingido (o GP recebe a variância de cada ponto).

    O gatilho nativo do OpenMC atua por tally, e aqui nêutrons e fótons são
    tallies separados: uma componente que nunca pontua impediria a parada. O
    controle é feito por fora: roda-se um bloco de lotes, lê-se o RSD de
    D = D_n + D_gama em cada detector e, se preciso, continua-se do statepoint
    (openmc -r) com o número de lotes estimado pela lei 1/sqrt(N), mais 15%.
    """
    bib = mo.nuclideos_da_biblioteca()
    t, o, _ = ler_config(a.doe, a.id)
    fonte = os.path.join(os.path.abspath(a.estagio1), "surface_source.h5")
    p2 = os.path.join(a.saida, f"run_{a.id:03d}", "producao")
    if os.path.isfile(os.path.join(p2, "resultado.json")) and not a.refazer:
        print(f"  id {a.id}: já concluído, pulando (use --refazer para rodar de novo)")
        return
    semente = a.semente + a.id
    m2, _ = mo.modelo_estagio2(t, o, bib, fonte, particulas=a.particulas, lotes=a.lotes,
                               semente=semente, janelas=a.janelas)
    tempos = {"producao_s": executar(m2, p2, a.threads)}
    rodadas = 1
    while True:
        rsd, lotes = rsd_total(p2)
        pior = max(rsd.values())
        print(f"  id {a.id}: {lotes} lotes, RSD radial {rsd['det_r']:.3f}, axial {rsd['det_e']:.3f}",
              flush=True)
        if pior <= a.rsd or lotes >= a.lotes_max:
            break
        por_lote = tempos["producao_s"] / lotes
        lim_tempo = int((a.tempo_max - tempos["producao_s"]) / por_lote) + lotes
        if lim_tempo <= lotes + 1:
            print(f"  id {a.id}: teto de tempo ({a.tempo_max:.0f} s) atingido", flush=True)
            break
        alvo = lotes * 4 if pior == float("inf") else int(np.ceil(lotes * (pior / a.rsd) ** 2 * 1.15))
        alvo = int(min(max(alvo, lotes + 5), a.lotes_max, lim_tempo))
        tempos["producao_s"] += continuar(p2, a.threads, alvo)
        rodadas += 1
    tempos["rodadas"] = rodadas
    res = pp.resultado_configuracao(p2, "dois_estagios", a.estagio1)
    res["meta_rsd_atingida"] = bool(pior <= a.rsd)
    _anexar_meta(res, a, t, o, tempos, p2)


def cmd_acoplado(a):
    bib = mo.nuclideos_da_biblioteca()
    t, o, _ = ler_config(a.doe, a.id)
    # --lotes e --lotes-max contam lotes ATIVOS, como no estágio 2.
    model, _ = mo.modelo_autovalor(t, o, bib, particulas=a.particulas,
                                   lotes=a.inativos + a.lotes, inativos=a.inativos,
                                   semente=a.semente + a.id, rsd_alvo=a.rsd,
                                   lotes_max=a.inativos + a.lotes_max)
    p = os.path.join(a.saida, f"run_{a.id:03d}")
    tempos = {"total_s": executar(model, p, a.threads)}
    res = pp.resultado_configuracao(p, "acoplado")
    _anexar_meta(res, a, t, o, tempos, p)


def _anexar_meta(res, a, t, o, tempos, pasta):
    res.update({"id": a.id, "ordem": o, "espessuras_cm": t.tolist(), "tempos": tempos,
                "massa_t": float(geometria.massa_t(t, o)),
                "volume_m3": float(geometria.volume_total_m3(t, o))})
    with open(os.path.join(pasta, "resultado.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    for d in ("det_r", "det_e"):
        x = res["doses"]["P_QF"][d]
        print(f"{d}: {x['total_mSv_h']:.3e} mSv/h (normalização P/(QF)), RSD {100 * x['rsd']:.1f}%")


def cmd_tabela(a):
    linhas = []
    for arq in sorted(glob.glob(os.path.join(a.saida, "run_*", "**", "resultado.json"),
                                recursive=True)):
        with open(arq, encoding="utf-8") as f:
            r = json.load(f)
        lin = {"id": r["id"], "ordem": r["ordem"], "massa_t": r["massa_t"],
               "volume_m3": r["volume_m3"], "modo": r["modo"],
               "lotes": r["lotes_executados"], "particulas": r["particulas_por_lote"]}
        lin.update({c: v for c, v in zip(geometria.COLUNAS_T, r["espessuras_cm"])})
        for norm, dd in r["doses"].items():
            for d, x in dd.items():
                for k in ("total_mSv_h", "rsd", "log10", "dp_log10", "rsd_n", "rsd_g"):
                    lin[f"{d}_{k}_{norm}"] = x[k]
        lin.update(r["tempos"])
        linhas.append(lin)
    if not linhas:
        print("Nenhum resultado encontrado.")
        return
    saida = os.path.join(a.saida, "resultados.csv")
    campos = sorted({k for l in linhas for k in l}, key=lambda k: (k not in ("id", "ordem"), k))
    with open(saida, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(linhas)
    print(f"{len(linhas)} configurações em {saida}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s1 = sub.add_parser("estagio1")
    s1.add_argument("--saida", required=True)
    s1.add_argument("--particulas", type=int, default=100000)
    s1.add_argument("--lotes", type=int, default=300)
    s1.add_argument("--inativos", type=int, default=200)
    s1.add_argument("--threads", type=int, default=8)
    s1.add_argument("--max-sitios", type=int, default=20_000_000)
    s1.add_argument("--t-ref", type=float, default=45.0, help="espessura de referência de cada camada (cm)")
    s1.add_argument("--o-ref", type=int, default=0, help="ordem de referência (0 = c-a-p)")
    s1.add_argument("--semente", type=int, default=2026110701)
    s1.set_defaults(func=cmd_estagio1)

    for nome, func in (("estagio2", cmd_estagio2), ("acoplado", cmd_acoplado)):
        s = sub.add_parser(nome)
        s.add_argument("--doe", required=True)
        s.add_argument("--id", type=int, required=True)
        s.add_argument("--saida", required=True)
        s.add_argument("--threads", type=int, default=8)
        s.add_argument("--rsd", type=float, default=config.RSD_ALVO_DESENV)
        s.add_argument("--semente", type=int, default=2026110800)
        s.add_argument("--particulas", type=int, default=20000)
        s.add_argument("--lotes", type=int, default=20, help="lotes do primeiro bloco (ativos)")
        s.add_argument("--lotes-max", type=int, default=2000)
        if nome == "estagio2":
            s.add_argument("--estagio1", required=True)
            s.add_argument("--refazer", action="store_true")
            s.add_argument("--tempo-max", type=float, default=900.0,
                           help="teto de tempo de transporte por configuração (s)")
            s.add_argument("--janelas", default="analiticas", choices=("analiticas", "nenhuma"),
                           help="'nenhuma' = cálculo analógico (só para comparação)")
        else:
            s.add_argument("--inativos", type=int, default=200)
        s.set_defaults(func=func)

    st = sub.add_parser("tabela")
    st.add_argument("--saida", required=True)
    st.set_defaults(func=cmd_tabela)

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
