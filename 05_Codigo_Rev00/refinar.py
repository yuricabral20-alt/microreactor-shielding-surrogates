#!/usr/bin/env python3
"""Segunda passada da campanha: mais tempo de transporte onde ele importa.

Regra fixada em 11/11/2026, ANTES de qualquer treino de substituto, e que usa
apenas a dose e o RSD calculados pelo OpenMC (nada do desempenho dos modelos):

  Elegível: configuração com RSD > meta (5 %) em algum detector.
  Classe A: algum detector com dose a menos de uma década da meta de
            0,1 mSv/h (0,01 a 1 mSv/h) e RSD acima de 5 %. É a faixa onde a
            restrição do NSGA-II decide.
  Classe B: fora da faixa, mas com RSD > 30 % em algum detector.
  Classe C: as demais elegíveis.
  Ordem: classe; dentro da classe, maior desvio-padrão em log10 primeiro.
  Desenvolvimento e teste reservado recebem a mesma regra (a ordem não olha o
  conjunto), para que o ruído dos dois conjuntos tenha a mesma origem.

Cada configuração é continuada do próprio statepoint (openmc -r), com até
--tempo-extra segundos a mais por passada; para antes se a meta vier. Depois
da 1.ª passada completa, as que continuam elegíveis nas classes A e B recebem
nova passada, até --passadas. Nada começa se não couber antes de --ate.

Retomável: o que já foi refinado numa passada fica registrado em
resultado.json ("refinamento") e é pulado. O resultado original da campanha
fica guardado em resultado_campanha.json, na mesma pasta.

Uso (dentro do contêiner, depois da campanha completa):
  python3 refinar.py --campanha /work/03_OpenMC/trabalho/rev00/campanha \
      --estagio1 /work/03_OpenMC/trabalho/rev00/estagio1 --threads 28 \
      --ate 2026-11-19T20:00-03:00
  python3 refinar.py ... --listar      (só mostra a fila, não roda nada)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev00 import config  # noqa: E402

DETS = ("det_r", "det_e")
FAIXA_DECADAS = 1.0      # classe A: |log10(D / meta)| <= 1
RSD_CLASSE_B = 0.30


def classificar(res, rsd_alvo=config.RSD_ALVO_DESENV, meta=config.META_DOSE_MSV_H):
    """Classe ('A', 'B', 'C' ou None) e prioridade (maior = antes) de um resultado."""
    doses = res["doses"]["P_QF"]
    alvo_log = math.log10(meta)
    na_faixa, sig_faixa, sig_todos, rsd_max = False, 0.0, 0.0, 0.0
    for d in DETS:
        x = doses[d]
        rsd = x["rsd"] if x["rsd"] == x["rsd"] else float("inf")      # NaN -> inf
        sig = x["dp_log10"] if x["dp_log10"] == x["dp_log10"] else float("inf")
        rsd_max = max(rsd_max, rsd)
        sig_todos = max(sig_todos, sig)
        y = x["log10"]
        if rsd > rsd_alvo and y == y and abs(y - alvo_log) <= FAIXA_DECADAS:
            na_faixa = True
            sig_faixa = max(sig_faixa, sig)
    if rsd_max <= rsd_alvo:
        return None, 0.0
    if na_faixa:
        return "A", sig_faixa
    if rsd_max > RSD_CLASSE_B:
        return "B", sig_todos
    return "C", sig_todos


def ler_resultados(campanha):
    out = {}
    for arq in glob.glob(os.path.join(campanha, "run_*", "producao", "resultado.json")):
        with open(arq, encoding="utf-8") as f:
            r = json.load(f)
        out[int(r["id"])] = (arq, r)
    return out


def fila(resultados, passada, classes, ids_max=None):
    """Configurações a refinar nesta passada, já ordenadas."""
    itens = []
    for i, (arq, r) in resultados.items():
        if ids_max is not None and i > ids_max:
            continue
        feitas = len(r.get("refinamento", {}).get("passadas", []))
        if feitas >= passada:
            continue
        c, prio = classificar(r)
        if c in classes:
            itens.append((("ABC".index(c), -prio, i), i, c, prio))
    itens.sort()
    return [(i, c, prio) for _, i, c, prio in itens]


def limpar_statepoint_corrompido(pasta):
    """Se a última rodada foi cortada no meio da gravação, apaga o statepoint ruim."""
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


def refinar_um(i, arq, r, classe, a, passada):
    import rodar
    from rev00 import posprocessamento as pp
    pasta = os.path.dirname(arq)
    original = os.path.join(pasta, "resultado_campanha.json")
    if not os.path.exists(original):
        shutil.copy2(arq, original)
    limpar_statepoint_corrompido(pasta)
    rsd0, lotes0 = rodar.rsd_total(pasta)
    tempo0 = float(r["tempos"].get("producao_s", 0.0)) + float(r["tempos"].get("refino_s", 0.0))
    por_lote = tempo0 / max(lotes0, 1)
    gasto, lotes = 0.0, lotes0
    rsd = rsd0
    while True:
        pior = max(rsd.values())
        if pior <= a.rsd:
            break
        lim_tempo = lotes + int((a.tempo_extra - gasto) / por_lote)
        if lim_tempo <= lotes + 1:
            break
        alvo = lotes * 4 if pior == float("inf") else int(math.ceil(lotes * (pior / a.rsd) ** 2 * 1.15))
        alvo = int(min(max(alvo, lotes + 5), lim_tempo))
        dt = rodar.continuar(pasta, a.threads, alvo)
        gasto += dt
        rsd, lotes = rodar.rsd_total(pasta)
        por_lote = (tempo0 + gasto) / lotes
        print(f"  id {i}: {lotes} lotes, RSD radial {rsd['det_r']:.3f}, axial {rsd['det_e']:.3f}",
              flush=True)

    novo = pp.resultado_configuracao(pasta, r["modo"], a.estagio1)   # regrava resultado.json
    for k in ("id", "ordem", "espessuras_cm", "massa_t", "volume_m3"):
        novo[k] = r[k]
    tempos = dict(r["tempos"])
    tempos["refino_s"] = float(tempos.get("refino_s", 0.0)) + gasto
    novo["tempos"] = tempos
    novo["meta_rsd_atingida"] = bool(max(rsd.values()) <= a.rsd)
    ref = r.get("refinamento", {"regra": "refinar.py, regra fixada em 11/11/2026", "passadas": []})
    ref["passadas"].append({"passada": passada, "classe": classe,
                            "lotes_antes": lotes0, "lotes_depois": lotes,
                            "rsd_antes": rsd0, "rsd_depois": rsd, "tempo_s": gasto,
                            "em": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    novo["refinamento"] = ref
    with open(arq, "w", encoding="utf-8") as f:
        json.dump(novo, f, indent=2)
    for d in DETS:
        x = novo["doses"]["P_QF"][d]
        print(f"{d}: {x['total_mSv_h']:.3e} mSv/h, RSD {100 * rsd0[d]:.1f}% -> {100 * x['rsd']:.1f}%",
              flush=True)
    return gasto


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--campanha", required=True)
    p.add_argument("--estagio1", required=True)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--rsd", type=float, default=config.RSD_ALVO_DESENV)
    p.add_argument("--tempo-extra", type=float, default=1800.0, help="segundos a mais por configuração e passada")
    p.add_argument("--passadas", type=int, default=3)
    p.add_argument("--ate", default="2026-11-19T20:00-03:00", help="não começa nada que termine depois disto")
    p.add_argument("--nids", type=int, default=280, help="exige a campanha completa antes de começar")
    p.add_argument("--listar", action="store_true")
    p.add_argument("--ids-max", type=int, default=None,
                   help="só ids <= este (ex.: 200 = só desenvolvimento, para o pôster)")
    p.add_argument("--classes", default=None,
                   help="classes da 1.ª passada (padrão ABC; passadas seguintes: AB)")
    a = p.parse_args()

    limite = datetime.fromisoformat(a.ate)
    res = ler_resultados(a.campanha)
    if len(res) < a.nids:
        print(f"Campanha incompleta ({len(res)} de {a.nids}). O refinamento só começa depois dela.")
        sys.exit(2)

    if a.listar:
        for passada in range(1, a.passadas + 1):
            classes = (a.classes or "ABC") if passada == 1 else "AB"
            f = fila(res, passada, classes, a.ids_max)
            print(f"Passada {passada}: {len(f)} configurações "
                  + " ".join(f"{c}={sum(1 for _, cc, _ in f if cc == c)}" for c in classes))
            for i, c, prio in f[:15]:
                print(f"  id {i:3d} classe {c} sigma_log10 {prio:.3f}")
            break
        return

    total = 0.0
    for passada in range(1, a.passadas + 1):
        classes = (a.classes or "ABC") if passada == 1 else "AB"
        if a.classes:
            classes = "".join(c for c in classes if c in a.classes)
        f = fila(ler_resultados(a.campanha), passada, classes, a.ids_max)
        print(f"=== passada {passada}: {len(f)} configurações na fila", flush=True)
        for i, c, prio in f:
            agora = datetime.now(timezone.utc)
            if (limite - agora).total_seconds() < a.tempo_extra:
                print(f"=== prazo {a.ate} alcançado; refinamento encerrado.", flush=True)
                return
            arq, r = ler_resultados(a.campanha)[i]
            print(f"  id {i}: passada {passada}, classe {c}", flush=True)
            total += refinar_um(i, arq, r, c, a, passada)
    print(f"=== refinamento concluído ({total / 3600:.1f} h de transporte).", flush=True)


if __name__ == "__main__":
    main()
