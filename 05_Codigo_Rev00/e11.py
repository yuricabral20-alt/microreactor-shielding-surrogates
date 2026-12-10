#!/usr/bin/env python3
"""E11 - replicas de rotulos de desenvolvimento (exploratoria).

Aprovada pelo Yuri em 03/12/2026; ordem alterada em 04/12/2026 (roda logo depois do id 1012).
Protocolo: claude/decisoes-2026-12-03-Q1-Q2-E11.md, secoes "Alteracao de 04/12/2026" e
"Protocolo da E11". Este arquivo e novo e nao altera nenhum arquivo congelado.

Modelo: o mesmo da campanha e das confirmacoes, sem alteracao:
  rev00.modelo_openmc.modelo_estagio2 com a fonte de superficie do estagio 1 (c-a-p, a da campanha),
  janelas de peso analiticas, 20 000 particulas por lote, primeiro bloco de 20 lotes;
  rodar.executar / rodar.continuar / rodar.rsd_total; pos-processamento por
  rev00.posprocessamento.resultado_configuracao; H*(10) depois pelo hstar10.py congelado.

Rodadas (ordem de execucao fixa; protocolo na versao de 04/12/2026, 10h):
  curta_054_s01..s05  id 54,  sementes 2026120301..2026120305
  curta_126_s11..s15  id 126, sementes 2026120311..2026120315
      Replicas curtas: o MESMO comando da campanha (campanha.sh), sem alteracao:
        rodar.py estagio2 --doe doe/doe_rev00.csv --id ID --estagio1 ... --saida ...
                          --threads N --tempo-max 900 --semente (SEMENTE - ID)
      (rodar.py usa semente = --semente + id; valores padrao: RSD 0,05, no maximo 2 000 lotes,
      primeiro bloco de 20 lotes, janelas analiticas). Parada: o primeiro destes tres eventos.
  longa_054_s21       id 54,  semente 2026120321, 6 h de transporte (21 600 s) ou RSD <= 2 %
                      nos dois detectores (mesma regra das confirmacoes)

Cada rodada fica em <saida>/<rodada>/run_XXX/producao/, uma rodada por pasta-base, para o
hstar10.py congelado (que identifica a linha pelo id) gerar um CSV por rodada.
Retomavel: transporte em blocos de no maximo 30 min com statepoint no fim de cada bloco;
uma rodada interrompida continua do ultimo statepoint (openmc -r).

Uso (dentro do conteiner):
  python3 e11.py --estagio1 /work/03_OpenMC/trabalho/rev00/estagio1 \
      --saida /work/03_OpenMC/trabalho/e11_replicas --threads 28 --fim-ts <epoch>
  python3 e11.py --saida ... --plano      (so mostra o plano e o estado, nao roda nada)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)

DOE = os.path.join(AQUI, "doe", "doe_rev00.csv")
PARTICULAS = 20000
LOTES_INICIAIS = 20
BLOCO_MAX_S = 1800.0
FOLGA_FIM_S = 600.0
ORCAMENTO_LONGA_S = 21600.0
RSD_PARADA = 0.02

TEMPO_MAX_CAMPANHA_S = 900   # campanha.sh: TEMPO=${TEMPO:-900}

RODADAS = ([(f"curta_054_s{k:02d}", 54, 2026120300 + k, "curta") for k in range(1, 6)]
           + [(f"curta_126_s{k:02d}", 126, 2026120300 + k, "curta") for k in range(11, 16)]
           + [("longa_054_s21", 54, 2026120321, "longa")])


def ler_linha(i):
    with open(DOE, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["id"]) == i:
                return r
    raise KeyError(i)


def pasta_de(saida, nome, i):
    return os.path.join(saida, nome, f"run_{i:03d}", "producao")


def ler_json(arq):
    if not os.path.isfile(arq):
        return None
    with open(arq, encoding="utf-8") as f:
        return json.load(f)


def gravar_json(arq, obj):
    tmp = arq + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, arq)


def estado(saida, nome, i):
    p = pasta_de(saida, nome, i)
    if os.path.isfile(os.path.join(p, "resultado.json")):
        return "concluida"
    if os.path.isfile(os.path.join(p, "progresso.json")):
        return "em_andamento"
    return "pendente"


def finalizar(nome, i, sem, tipo, linha, pasta, prog, a, rsd, alvo):
    import numpy as np
    from rev00 import geometria
    from rev00 import posprocessamento as pp
    res = pp.resultado_configuracao(pasta, "dois_estagios", a.estagio1)
    t = np.array([float(linha[c]) for c in geometria.COLUNAS_T])
    o = int(linha["ordem"])
    res.update({"id": i, "ordem": o, "espessuras_cm": t.tolist(),
                "massa_t": float(geometria.massa_t(t, o)),
                "volume_m3": float(geometria.volume_total_m3(t, o)),
                "tempos": {"producao_s": prog["tempo_s"], "blocos": prog["blocos"],
                           "sessoes": prog["sessoes"]},
                "e11": {"rodada": nome, "tipo": tipo, "semente": sem, "alvo": alvo,
                        "rsd_final": rsd,
                        "regra": "e11.py, protocolo de 03/12/2026 com alteracao de 04/12/2026"}})
    gravar_json(os.path.join(pasta, "resultado.json"), res)
    for d in ("det_r", "det_e"):
        x = res["doses"]["P_QF"][d]
        print(f"    {nome} {d}: {x['total_mSv_h']:.3e} mSv/h (dose efetiva, P/(QF)), "
              f"RSD {100 * x['rsd']:.1f}%", flush=True)


def rodar_curta(nome, i, sem, a, fim):
    """Replica curta: chama o rodar.py estagio2 da campanha, sem alteracao. Devolve True se concluiu.
    Nao e retomavel no meio (dura no maximo cerca de 15 min); se for interrompida, recomeca do zero
    na proxima sessao com a mesma semente (o rodar.py apaga statepoints antigos da pasta)."""
    import subprocess
    if fim - time.time() < FOLGA_FIM_S + TEMPO_MAX_CAMPANHA_S + 300:
        return False
    print(f"  {nome}: inicio ({datetime.now().strftime('%d/%m %H:%M')}), id {i}, semente {sem}, "
          f"regra da campanha (RSD 0,05 / 2 000 lotes / {TEMPO_MAX_CAMPANHA_S} s)", flush=True)
    cmd = [sys.executable, os.path.join(AQUI, "rodar.py"), "estagio2", "--doe", DOE, "--id", str(i),
           "--estagio1", a.estagio1, "--saida", os.path.join(a.saida, nome),
           "--threads", str(a.threads), "--tempo-max", str(TEMPO_MAX_CAMPANHA_S),
           "--semente", str(sem - i)]
    rc = subprocess.run(cmd, cwd=AQUI).returncode
    if rc != 0:
        raise RuntimeError(f"rodar.py terminou com codigo {rc} em {nome}")
    arq = os.path.join(pasta_de(a.saida, nome, i), "resultado.json")
    r = ler_json(arq)
    r["e11"] = {"rodada": nome, "tipo": "curta", "semente": sem,
                "regra": "rodar.py estagio2 da campanha, --tempo-max 900, padroes (RSD 0,05, 2 000 lotes)",
                "comando": " ".join(cmd[1:])}
    gravar_json(arq, r)
    print(f"    {nome}: {r['lotes_executados']} lotes, {r['tempos']['producao_s']:.0f} s", flush=True)
    return True


def rodar_uma(nome, i, sem, tipo, a, fim):
    """Rodada longa: avanca ate concluir ou ate o fim da sessao. Devolve True se concluiu."""
    if tipo == "curta":
        return rodar_curta(nome, i, sem, a, fim)
    import rodar
    from rev00 import modelo_openmc as mo
    from confirmar import limpar_statepoint_corrompido
    linha = ler_linha(i)
    pasta = pasta_de(a.saida, nome, i)
    arq_prog = os.path.join(pasta, "progresso.json")
    alvo = {"orcamento_s": ORCAMENTO_LONGA_S, "rsd_parada": RSD_PARADA}
    prog = ler_json(arq_prog)
    rotulo = datetime.fromtimestamp(a.inicio).isoformat(timespec="seconds")
    if prog is None:
        if fim - time.time() < FOLGA_FIM_S + 600:
            return False
        import numpy as np
        from rev00 import geometria
        print(f"  {nome}: inicio ({datetime.now().strftime('%d/%m %H:%M')}), id {i}, "
              f"semente {sem}, alvo {alvo}", flush=True)
        t = np.array([float(linha[c]) for c in geometria.COLUNAS_T])
        fonte = os.path.join(os.path.abspath(a.estagio1), "surface_source.h5")
        m2, _ = mo.modelo_estagio2(t, int(linha["ordem"]), mo.nuclideos_da_biblioteca(), fonte,
                                   particulas=PARTICULAS, lotes=LOTES_INICIAIS,
                                   semente=sem, janelas="analiticas")
        dt = rodar.executar(m2, pasta, a.threads)
        prog = {"rodada": nome, "id": i, "semente": sem, "tempo_s": dt, "blocos": 1,
                "sessoes": [rotulo]}
        gravar_json(arq_prog, prog)
    else:
        limpar_statepoint_corrompido(pasta)
        if rotulo not in prog["sessoes"]:
            prog["sessoes"].append(rotulo)
            gravar_json(arq_prog, prog)
        print(f"  {nome}: retomada com {prog['tempo_s'] / 3600:.2f} h", flush=True)

    while True:
        rsd, lotes = rodar.rsd_total(pasta)
        print(f"    {nome}: {lotes} lotes, {prog['tempo_s'] / 3600:.2f} h, "
              f"RSD radial {rsd['det_r']:.3f}, axial {rsd['det_e']:.3f}", flush=True)
        por_lote = prog["tempo_s"] / max(lotes, 1)
        resta_orc = ORCAMENTO_LONGA_S - prog["tempo_s"]
        if max(rsd.values()) <= RSD_PARADA or resta_orc < por_lote:
            finalizar(nome, i, sem, tipo, linha, pasta, prog, a, rsd, alvo)
            return True
        faltam = int(resta_orc / por_lote)
        resta_sessao = fim - time.time() - FOLGA_FIM_S
        n_novos = min(faltam, int(min(resta_sessao, BLOCO_MAX_S) / por_lote))
        if n_novos < 1:
            print(f"    {nome}: sessao encerrada no meio; continua na proxima.", flush=True)
            return False
        prog["tempo_s"] += rodar.continuar(pasta, a.threads, lotes + n_novos)
        prog["blocos"] += 1
        gravar_json(arq_prog, prog)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--estagio1", default="/work/03_OpenMC/trabalho/rev00/estagio1")
    p.add_argument("--saida", required=True)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--fim-ts", type=float, default=None, help="fim da sessao (epoch UTC)")
    p.add_argument("--plano", action="store_true")
    a = p.parse_args(argv)
    if os.path.normpath(a.saida).split(os.sep)[-2:-1] == ["rev00"]:
        sys.exit("A E11 nao grava dentro de trabalho/rev00/.")
    a.inicio = time.time()
    fim = a.fim_ts or (a.inicio + 12 * 3600.0)
    os.makedirs(a.saida, exist_ok=True)
    print(f"=== E11: inicio {datetime.now().strftime('%d/%m/%Y %H:%M')}, "
          f"fim da sessao {datetime.fromtimestamp(fim).strftime('%d/%m %H:%M')}, {a.threads} threads",
          flush=True)
    for nome, i, sem, tipo in RODADAS:
        e = estado(a.saida, nome, i)
        if a.plano:
            alvo = (f"regra da campanha, rodar.py --semente {sem - i}" if tipo == "curta"
                    else "6 h ou RSD 2 %")
            print(f"  {nome}: id {i}, semente {sem}, {alvo}, estado {e}")
            continue
        if e == "concluida":
            continue
        if not rodar_uma(nome, i, sem, tipo, a, fim):
            break
    feitas = sum(estado(a.saida, n, i) == "concluida" for n, i, _, _ in RODADAS)
    msg = f"E11: {feitas} de {len(RODADAS)} rodadas concluidas."
    print("=== " + msg, flush=True)
    with open(os.path.join(a.saida, "ultima_sessao_e11.txt"), "w", encoding="utf-8") as f:
        f.write(msg + "\n")


if __name__ == "__main__":
    main()
