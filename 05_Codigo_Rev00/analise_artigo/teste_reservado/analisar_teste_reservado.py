#!/usr/bin/env python3
"""Analise do teste reservado (plano congelado, secao 3), feita depois da abertura unica.

Usa so funcoes congeladas de rev00/estatistica.py, sem alterar nada:
 - 3.4 comparacoes principais: fisica - controle e fisica - bruta, Wilcoxon exato
   bilateral, Holm dentro de cada familia de 12 (3 tamanhos x 2 detectores x 2 modelos);
 - 3.5 ablacao: fisica_sem_<bloco> - fisica, uma familia de 12 por bloco;
 - 3.6 treino com o conjunto completo (183): descritivo;
 - 3.7 custo amostral com erro-alvo 0,70 no log10;
 - 3.8 exploratorio: as mesmas comparacoes com o RMSE so nos pontos com RSD <= 20 %;
 - medianas de RMSE, MAE e R2 por celula e comparacao descritiva com a validacao congelada.
Uso: python analisar_teste_reservado.py <metricas_teste> <metricas_validacao> <base_csv> <saida>
"""
import os
import sys

import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(AQUI, "..", "..")))
from rev00 import atributos, estatistica, experimento  # noqa: E402

ERRO_ALVO = 0.70


def main(arq_teste, arq_val, arq_base, saida):
    os.makedirs(saida, exist_ok=True)
    df = pd.read_csv(arq_teste)
    val = pd.read_csv(arq_val)
    out = []

    # contagem de configuracoes (relato obrigatorio, secao 1.4)
    doe = pd.read_csv(os.path.join(AQUI, "..", "..", "doe", "doe_rev00.csv"))
    base = experimento.carregar_base(os.path.join(AQUI, "..", "..", "doe", "doe_rev00.csv"),
                                     arq_base, "Hstar")
    excl = base.attrs["excluidas"]
    n_tes_doe = int((doe["conjunto"] == "teste").sum())
    n_tes_ok = int((base["conjunto"] == "teste").sum())
    excl_tes = [i for i in excl if i in set(doe.loc[doe["conjunto"] == "teste", "id"])]
    out.append(f"Teste reservado: {n_tes_doe} configuracoes no DOE, {n_tes_ok} com dose nos dois detectores, "
               f"{len(excl_tes)} excluidas (ids {excl_tes}).")
    out.append(f"Linhas de metricas: {len(df)}; tamanhos {sorted(df['n'].unique())}; "
               f"representacoes {sorted(df['repr'].unique())}.")

    # medianas
    med = df.groupby(["n", "det", "modelo", "repr"])[["rmse", "mae", "r2"]].median().reset_index()
    med.to_csv(os.path.join(saida, "medianas_teste.csv"), index=False)
    for met in ("rmse", "mae", "r2"):
        tab = med.pivot_table(index=["det", "modelo", "n"], columns="repr", values=met)
        out.append(f"\n=== Mediana de {met.upper()} no teste (log10 de H*(10) em mSv/h) ===\n"
                   + tab[["bruta", "controle", "fisica", "fisica_sem_geometria",
                          "fisica_sem_material", "fisica_sem_transporte"]].round(3).to_string())

    # 3.4 principais e 3.5 ablacao
    tabs = []
    for b in ("controle", "bruta"):
        t = estatistica.comparacoes_pareadas(df, "fisica", b)
        t["tipo"] = "principal"
        tabs.append(t)
    for bl in atributos.BLOCOS_ABLACAO:
        t = estatistica.comparacoes_pareadas(df, f"fisica_sem_{bl}", "fisica")
        t["tipo"] = "ablacao"
        tabs.append(t)
    par = pd.concat(tabs, ignore_index=True)
    par.to_csv(os.path.join(saida, "tabela_pareada_teste.csv"), index=False)
    out.append("\n=== Comparacoes pareadas no teste (negativo favorece o primeiro termo; Holm por familia de 12) ===\n"
               + par.round(4).to_string(index=False))
    sig = par[par["p_holm"] < 0.05]
    out.append("\nCelulas com p de Holm < 0,05: " + ("nenhuma" if sig.empty else "\n" + sig.round(4).to_string(index=False)))

    # 3.6 descritivo com o conjunto completo
    out.append("\n=== Treino com o conjunto completo (183), RMSE no teste, descritivo ===\n"
               + estatistica.descritivo_200(df).round(3).to_string())

    # 3.7 custo amostral
    ca = estatistica.custo_amostral(df[df["repr"].isin(["bruta", "controle", "fisica"])], ERRO_ALVO)
    ca.to_csv(os.path.join(saida, "custo_amostral_teste.csv"), index=False)
    out.append(f"\n=== Custo amostral, erro-alvo {ERRO_ALVO} (RMSE mediano do log10) ===\n" + ca.to_string(index=False))

    # 3.8 exploratorio RSD <= 20 %
    ex = []
    for b in ("controle", "bruta"):
        t = estatistica.comparacoes_pareadas(df, "fisica", b, metrica="rmse_rsd20")
        ex.append(t)
    ex = pd.concat(ex, ignore_index=True)
    ex.to_csv(os.path.join(saida, "tabela_pareada_teste_exploratoria_rsd20.csv"), index=False)
    out.append(f"\n=== EXPLORATORIO: RMSE so nos pontos de teste com RSD <= 20 % "
               f"(n pontos por detector: {sorted(df.groupby('det')['n_ev_rsd20'].first().to_dict().items())}) ===\n"
               + ex.round(4).to_string(index=False))

    # comparacao descritiva com a validacao congelada (mesmo ambiente)
    mv = val.groupby(["n", "det", "modelo", "repr"])["rmse"].median().rename("rmse_val")
    mt = df.groupby(["n", "det", "modelo", "repr"])["rmse"].median().rename("rmse_teste")
    cmp_ = pd.concat([mv, mt], axis=1).dropna().reset_index()
    cmp_ = cmp_[cmp_["repr"].isin(["bruta", "controle", "fisica"])]
    cmp_["teste_menos_val"] = cmp_["rmse_teste"] - cmp_["rmse_val"]
    cmp_.to_csv(os.path.join(saida, "teste_vs_validacao.csv"), index=False)
    out.append("\n=== RMSE mediano: teste x validacao congelada (n = 25, 50, 100) ===\n"
               + cmp_.round(3).to_string(index=False))
    out.append(f"\nDiferenca teste - validacao: mediana {cmp_['teste_menos_val'].median():.3f}, "
               f"min {cmp_['teste_menos_val'].min():.3f}, max {cmp_['teste_menos_val'].max():.3f}")

    txt = "\n".join(out)
    with open(os.path.join(saida, "RESULTADO_TESTE_RESERVADO.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main(*sys.argv[1:5])
