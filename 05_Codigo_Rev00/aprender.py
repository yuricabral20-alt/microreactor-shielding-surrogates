#!/usr/bin/env python3
"""Etapa barata: representações, treino, estatística e NSGA-II (não precisa de OpenMC).

Pré-requisitos: doe/doe_rev00.csv, doe/sequencias.csv, o resultados.csv da
campanha (rodar.py tabela) e rev00/coeficientes.json preenchido (pendência #9).

  python3 aprender.py experimento --resultados CAMINHO/resultados.csv --avaliacao validacao
  python3 aprender.py experimento --resultados ... --avaliacao teste        (USO ÚNICO)
  python3 aprender.py estatistica --metricas saida_aprendizado/metricas_teste.csv --erro-alvo 0.05
  python3 aprender.py otimizar --resultados ... --repr fisica      (repetir para controle e bruta)
  python3 aprender.py confirmacoes                                  (escolhe as 20, regra fixa)
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev00 import atributos, estatistica, experimento, otimizacao  # noqa: E402
from rev00.modelos import GPDose  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))


def _base(a):
    base = experimento.carregar_base(a.doe, a.resultados, a.normalizacao)
    seqs = pd.read_csv(a.sequencias).drop(columns="sequencia").to_numpy()
    return base, seqs


def cmd_experimento(a):
    base, seqs = _base(a)
    coef = atributos.carregar_coeficientes(a.coef)
    op = {"gp": {"ard": not a.gp_isotropico, "categ": a.gp_categ}}
    df = experimento.rodar(base, seqs, coef, a.saida, avaliacao=a.avaliacao, opcoes=op,
                           rotulo=a.rotulo)
    print(df.groupby(["n", "det", "modelo", "repr"])["rmse"].median().unstack("repr").round(4))


def cmd_estatistica(a):
    df = pd.read_csv(a.metricas)
    for b in ("controle", "bruta"):
        print(f"\n=== física - {b} (negativo favorece a física) ===")
        print(estatistica.comparacoes_pareadas(df, "fisica", b).round(4).to_string(index=False))
    print("\n=== ablação: física sem bloco - física (positivo = o bloco ajudava) ===")
    for bl in atributos.BLOCOS_ABLACAO:
        print(estatistica.comparacoes_pareadas(df, f"fisica_sem_{bl}", "fisica")
              .round(4).to_string(index=False))
    print("\n=== treino com 200 (descritivo) ===")
    print(estatistica.descritivo_200(df).round(4))
    if a.erro_alvo:
        print(f"\n=== custo amostral, erro-alvo {a.erro_alvo} década ===")
        print(estatistica.custo_amostral(df, a.erro_alvo).to_string(index=False))


def cmd_otimizar(a):
    base, _ = _base(a)
    coef = atributos.carregar_coeficientes(a.coef)
    dev = base[base["conjunto"] == "desenv"]
    t = dev[["t_c_r", "t_a_r", "t_p_r", "t_c_e", "t_a_e", "t_p_e"]].to_numpy()
    o = dev["ordem"].to_numpy()
    X = atributos.representacao(t, o, a.repr, coef if a.repr == "fisica" else None)
    mods = {d: GPDose(ard=not a.gp_isotropico, categ=a.gp_categ).fit(
        X, o, dev[f"y_{d}"].to_numpy(), dev[f"sy_{d}"].to_numpy()) for d in ("det_r", "det_e")}
    kw = {} if a.k_sigma is None else {"k_sigma": a.k_sigma}
    frente = otimizacao.otimizar(mods, a.repr, coef, pop=a.pop, geracoes=a.geracoes,
                                 semente=a.semente, **kw)
    os.makedirs(a.saida, exist_ok=True)
    arq = os.path.join(a.saida, f"frente_{a.repr}.csv")
    frente.to_csv(arq, index=False)
    print(f"{len(frente)} projetos na frente; gravado em {arq}")


def cmd_confirmacoes(a):
    frentes = {r: pd.read_csv(os.path.join(a.saida, f"frente_{r}.csv"))
               for r in ("fisica", "controle", "bruta")}
    sel = otimizacao.selecionar_confirmacoes(frentes)
    arq = os.path.join(a.saida, "confirmacoes_20.csv")
    sel.to_csv(arq, index=False)
    print(sel[["id_confirmacao", "repr", "ordem", "massa_t", "volume_m3"]].to_string(index=False))
    print("gravado em", arq)


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for nome, f in (("experimento", cmd_experimento), ("otimizar", cmd_otimizar)):
        s = sub.add_parser(nome)
        s.add_argument("--resultados", required=True)
        s.add_argument("--doe", default=os.path.join(AQUI, "doe", "doe_rev00.csv"))
        s.add_argument("--sequencias", default=os.path.join(AQUI, "doe", "sequencias.csv"))
        s.add_argument("--coef", default=atributos.ARQ_COEFICIENTES)
        s.add_argument("--normalizacao", default="P_QF", choices=("P_Q", "P_QF", "aquecimento", "Hstar"))
        s.add_argument("--saida", default=os.path.join(AQUI, "saida_aprendizado"))
        s.add_argument("--gp-categ", default="produto", choices=("produto", "onehot", "nenhuma"))
        s.add_argument("--gp-isotropico", action="store_true")
        s.set_defaults(func=f)
    se = sub.choices["experimento"]
    se.add_argument("--avaliacao", default="validacao", choices=("validacao", "teste"))
    se.add_argument("--rotulo", default="")
    so = sub.choices["otimizar"]
    so.add_argument("--repr", default="fisica", choices=("bruta", "controle", "fisica"))
    so.add_argument("--pop", type=int, default=100)
    so.add_argument("--geracoes", type=int, default=200)
    so.add_argument("--semente", type=int, default=1)
    so.add_argument("--k-sigma", type=float, default=None,
                    help="padrão: config.K_SIGMA_RESTRICAO (1,645); 0 = otimizar pela média")
    sc = sub.add_parser("confirmacoes")
    sc.add_argument("--saida", default=os.path.join(AQUI, "saida_aprendizado"))
    sc.set_defaults(func=cmd_confirmacoes)
    st = sub.add_parser("estatistica")
    st.add_argument("--metricas", required=True)
    st.add_argument("--erro-alvo", type=float, default=None)
    st.set_defaults(func=cmd_estatistica)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
