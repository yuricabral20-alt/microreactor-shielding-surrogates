#!/usr/bin/env python3
"""Sessões de confirmação no OpenMC (plano congelado, seção 6, e desvio 1 / D13).

Regra (fixada em 25/11/2026, antes de qualquer confirmação):
  - Lista e ordem: analise_artigo/doe_confirmacoes_d13.csv (ids 1001 a 1018), em ordem de id.
  - Mesmo modelo em dois estágios da campanha: fonte de superfície do estágio 1, janelas de
    peso analíticas, 20 000 partículas por lote, primeiro bloco de 20 lotes
    (rev00.modelo_openmc.modelo_estagio2 e rodar.executar, sem alteração).
  - Semente: 2026110800 + id (o mesmo padrão do rodar.py, distinta das da campanha, ids 1 a 280).
  - Orçamento de transporte: 21 600 s (6 h) por confirmação. Para antes só se o RSD da dose total
    chegar a 2 % nos dois detectores.
  - Sessão: no máximo --sessao-h horas de relógio a partir do início deste programa. O transporte
    corre em blocos de no máximo 30 min, e cada bloco termina com um statepoint gravado. Se a
    sessão acabar no meio de uma confirmação, a próxima sessão continua do último statepoint
    (openmc -r), somando o tempo já gasto.
  - Data de corte: nenhuma confirmação nova começa depois de --corte (08/12/2026 23:59, Brasília).
    As já começadas podem terminar depois.

Progresso de cada confirmação em <saida>/run_XXXX/producao/progresso.json. Resultado final em
resultado.json (mesmo formato da campanha), H*(10) depois por hstar10.py <saida> <csv> --atual.

Uso (dentro do contêiner):
  python3 confirmar.py --estagio1 /work/03_OpenMC/trabalho/rev00/estagio1 \
      --saida /work/03_OpenMC/trabalho/rev00/confirmacao --threads 28
  python3 confirmar.py ... --listar        (só mostra o estado, não roda nada)
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)

ORCAMENTO_S = 21600.0
RSD_PARADA = 0.02
BLOCO_MAX_S = 1800.0
FOLGA_FIM_S = 600.0          # reserva para pós-processamento e H*(10) no fim da sessão
MIN_INICIO_S = 600.0         # não começa confirmação nova com menos que isto além da folga
SEMENTE_BASE = 2026110800
PARTICULAS = 20000
LOTES_INICIAIS = 20
DOE = os.path.join(AQUI, "analise_artigo", "doe_confirmacoes_d13.csv")


def ler_doe(arq=DOE):
    with open(arq, newline="", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    return sorted(linhas, key=lambda r: int(r["id"]))


def pasta_de(saida, i):
    return os.path.join(saida, f"run_{i:03d}", "producao")


def ler_json(arq, padrao=None):
    if not os.path.isfile(arq):
        return padrao
    with open(arq, encoding="utf-8") as f:
        return json.load(f)


def gravar_json(arq, obj):
    tmp = arq + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, arq)


def estado(saida, i):
    p = pasta_de(saida, i)
    if os.path.isfile(os.path.join(p, "resultado.json")):
        return "concluida"
    if ler_json(os.path.join(p, "progresso.json")):
        return "em_andamento"
    return "pendente"


def limpar_statepoint_corrompido(pasta):
    """Se a última rodada foi cortada durante a gravação, apaga o statepoint ruim (como refinar.py)."""
    import h5py
    from rev00 import posprocessamento as pp
    while True:
        sp = pp.statepoint_final(pasta)
        try:
            with h5py.File(sp, "r") as f:
                f["n_batches"][()]
            return sp
        except Exception:
            print(f"    statepoint corrompido removido: {os.path.basename(sp)}", flush=True)
            os.remove(sp)


def finalizar(i, linha, pasta, prog, a, rsd):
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
                "confirmacao": {"orcamento_s": ORCAMENTO_S, "rsd_parada": RSD_PARADA,
                                "semente": SEMENTE_BASE + i, "rsd_final": rsd,
                                "regra": "confirmar.py, plano congelado secao 6 e desvio 1 (D13)"},
                "meta_rsd_atingida": bool(max(rsd.values()) <= RSD_PARADA)})
    gravar_json(os.path.join(pasta, "resultado.json"), res)
    for d in ("det_r", "det_e"):
        x = res["doses"]["P_QF"][d]
        print(f"    {d}: {x['total_mSv_h']:.3e} mSv/h (dose efetiva, P/(QF)), RSD {100 * x['rsd']:.1f}%",
              flush=True)


def rodar_um(i, linha, a, fim_sessao, ops):
    """Avança uma confirmação até concluir ou até a sessão acabar. Devolve True se concluiu."""
    pasta = pasta_de(a.saida, i)
    arq_prog = os.path.join(pasta, "progresso.json")
    prog = ler_json(arq_prog)
    agora = ops["relogio"]()
    if prog is None:
        if agora > a.corte_ts:
            print(f"  id {i}: data de corte alcançada; não começa.", flush=True)
            return False
        if fim_sessao - agora < FOLGA_FIM_S + MIN_INICIO_S:
            return False
        print(f"  id {i}: início ({datetime.now().strftime('%d/%m %H:%M')})", flush=True)
        dt = ops["primeiro_bloco"](i, linha, pasta, a)
        prog = {"id": i, "tempo_s": dt, "blocos": 1, "sessoes": [a.rotulo_sessao]}
        gravar_json(arq_prog, prog)
    else:
        ops["limpar"](pasta)
        if a.rotulo_sessao not in prog["sessoes"]:
            prog["sessoes"].append(a.rotulo_sessao)
            gravar_json(arq_prog, prog)
        print(f"  id {i}: retomada com {prog['tempo_s'] / 3600:.2f} h já calculadas", flush=True)

    while True:
        rsd, lotes = ops["rsd_total"](pasta)
        print(f"    id {i}: {lotes} lotes, {prog['tempo_s'] / 3600:.2f} h, "
              f"RSD radial {rsd['det_r']:.3f}, axial {rsd['det_e']:.3f}", flush=True)
        resta_orc = ORCAMENTO_S - prog["tempo_s"]
        por_lote = prog["tempo_s"] / max(lotes, 1)
        if max(rsd.values()) <= RSD_PARADA or resta_orc < por_lote:
            ops["finalizar"](i, linha, pasta, prog, a, rsd)
            return True
        resta_sessao = fim_sessao - ops["relogio"]() - FOLGA_FIM_S
        bloco_s = min(resta_orc, resta_sessao, BLOCO_MAX_S)
        n_novos = int(bloco_s / por_lote)
        if n_novos < 1:
            print(f"    id {i}: sessão encerrada no meio; continua na próxima.", flush=True)
            return False
        dt = ops["continuar"](pasta, a.threads, lotes + n_novos)
        prog["tempo_s"] += dt
        prog["blocos"] += 1
        gravar_json(arq_prog, prog)


def ops_reais():
    import rodar
    from rev00 import modelo_openmc as mo

    def primeiro_bloco(i, linha, pasta, a):
        import numpy as np
        from rev00 import geometria
        t = np.array([float(linha[c]) for c in geometria.COLUNAS_T])
        o = int(linha["ordem"])
        fonte = os.path.join(os.path.abspath(a.estagio1), "surface_source.h5")
        m2, _ = mo.modelo_estagio2(t, o, mo.nuclideos_da_biblioteca(), fonte,
                                   particulas=PARTICULAS, lotes=LOTES_INICIAIS,
                                   semente=SEMENTE_BASE + i, janelas="analiticas")
        return rodar.executar(m2, pasta, a.threads)

    return {"relogio": time.time, "primeiro_bloco": primeiro_bloco, "continuar": rodar.continuar,
            "rsd_total": rodar.rsd_total, "limpar": limpar_statepoint_corrompido,
            "finalizar": finalizar}


def resumo(saida, doe):
    linhas = []
    for r in doe:
        i = int(r["id"])
        e = estado(saida, i)
        prog = ler_json(os.path.join(pasta_de(saida, i), "progresso.json"), {}) or {}
        linhas.append((i, e, prog.get("tempo_s", 0.0)))
    return linhas


def main(argv=None, ops=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--estagio1", required=True)
    p.add_argument("--saida", required=True)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--sessao-h", type=float, default=12.0)
    p.add_argument("--corte", default="2026-12-08T23:59-03:00")
    p.add_argument("--doe", default=DOE)
    p.add_argument("--listar", action="store_true")
    p.add_argument("--teste", action="store_true",
                   help="só para conferir a instalação: 240 s por confirmação, blocos de 60 s; "
                        "usar com --saida numa pasta de teste, nunca na pasta oficial")
    a = p.parse_args(argv)
    global ORCAMENTO_S, BLOCO_MAX_S, FOLGA_FIM_S, MIN_INICIO_S
    if a.teste:
        if os.path.basename(os.path.normpath(a.saida)) == "confirmacao":
            sys.exit("--teste não pode gravar na pasta oficial 'confirmacao'.")
        ORCAMENTO_S, BLOCO_MAX_S, FOLGA_FIM_S, MIN_INICIO_S = 240.0, 60.0, 60.0, 120.0
    else:
        ORCAMENTO_S, BLOCO_MAX_S, FOLGA_FIM_S, MIN_INICIO_S = 21600.0, 1800.0, 600.0, 600.0
    ops = ops or ({} if a.listar else ops_reais())
    relogio = ops.get("relogio", time.time)
    inicio = relogio()
    fim_sessao = inicio + a.sessao_h * 3600.0
    a.corte_ts = datetime.fromisoformat(a.corte).timestamp()
    a.rotulo_sessao = datetime.fromtimestamp(inicio, timezone.utc).isoformat(timespec="seconds")
    doe = ler_doe(a.doe)
    os.makedirs(a.saida, exist_ok=True)

    if not a.listar:
        print(f"=== sessão: início {datetime.now().strftime('%d/%m/%Y %H:%M')}, "
              f"duração máxima {a.sessao_h:.2f} h, {a.threads} threads", flush=True)
        for r in doe:
            i = int(r["id"])
            if estado(a.saida, i) == "concluida":
                continue
            if not rodar_um(i, r, a, fim_sessao, ops):
                break

    linhas = resumo(a.saida, doe)
    feitas = [i for i, e, _ in linhas if e == "concluida"]
    andamento = [(i, t) for i, e, t in linhas if e == "em_andamento"]
    texto = [f"Confirmações concluídas: {len(feitas)} de {len(linhas)}."]
    if andamento:
        texto += [f"Em andamento: id {i} com {t / 3600:.1f} h de 6 h." for i, t in andamento]
    pend = [i for i, e, _ in linhas if e == "pendente"]
    texto.append(f"Pendentes: {len(pend)}." + (f" Próxima: id {pend[0]}." if pend and not andamento else ""))
    texto.append("Sessão encerrada. Pode desligar o computador." if not a.listar else "")
    msg = "\n".join(x for x in texto if x)
    print("=== " + msg.replace("\n", "\n=== "), flush=True)
    with open(os.path.join(a.saida, "ultima_sessao.txt"), "w", encoding="utf-8") as f:
        f.write(msg + "\n")
    return linhas


if __name__ == "__main__":
    main()
