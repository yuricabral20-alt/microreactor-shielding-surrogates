"""Carga comum das exploratórias (só leitura dos arquivos congelados)."""
import sys
sys.path.insert(0, "/home/claude/expl/cod")
import numpy as np, pandas as pd
from rev00 import experimento, atributos
B = "/mnt/user-data/uploads/Artigo_IA"
DOE = B + "/05_Codigo_Rev00/doe/doe_rev00.csv"
RES = B + "/03_OpenMC/trabalho/rev00/campanha/hstar10_refinado_poster_2026-11-15.csv"
SEQ = B + "/05_Codigo_Rev00/doe/sequencias.csv"
VAL = B + "/05_Codigo_Rev00/analise_artigo/validacao_congelada/metricas_validacao_congelado.csv"
COLS_T = ["t_c_r", "t_a_r", "t_p_r", "t_c_e", "t_a_e", "t_p_e"]

def base_desenv():
    """Só o desenvolvimento com dose (183). As linhas de teste são descartadas aqui."""
    b = experimento.carregar_base(DOE, RES, "Hstar")
    b = b[b["conjunto"] == "desenv"].reset_index(drop=True)
    assert len(b) == 183 and set(b["conjunto"]) == {"desenv"}
    return b

def sequencias():
    return pd.read_csv(SEQ).drop(columns="sequencia").to_numpy()

def divisoes(base, seqs, tamanhos=(25, 50, 100)):
    """Mesmas divisões do experimento congelado: treino = primeiros n disponíveis, validação = resto do desenvolvimento."""
    pos = {int(i): k for k, i in enumerate(base["id"])}
    todos = np.arange(len(base))
    for n in tamanhos:
        for s in range(len(seqs)):
            disp = [pos[int(i)] for i in seqs[s] if int(i) in pos]
            if len(disp) < n:
                continue
            tr = np.array(disp[:n]); ev = np.setdiff1d(todos, tr)
            yield n, s, tr, ev
