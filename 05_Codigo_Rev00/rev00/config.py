"""Parâmetros do estudo (Rev.00 do professor + sugestões de 20/10/2026).

Tudo o que ainda depende de resposta do professor está marcado com PENDENTE e o
número da pendência na §15 do 00-PONTO-DE-PARTIDA.md. Os valores atuais são os
propostos no próprio documento; trocar aqui muda o estudo inteiro de forma
consistente (DOE, modelo OpenMC, massa, atributos).
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Contêiner (modelo do professor, simulate_reutilizavel.py)
# ---------------------------------------------------------------------------
# Planos do script: x em [-601.5, 601.5], y em [-117, 117], z em [-119.5, 119.5].
# Atenção: compute_weight_volume() do professor usa Ly = 235, mas a geometria de
# transporte usa 234 (y = ±117). Adotamos 234, que é o que o OpenMC transporta e
# é coerente com os 121–587 m3 citados no resumo expandido.
CONTEINER_SEMI_CM = (601.5, 117.0, 119.5)
DIMENSOES_CONTEINER_CM = tuple(2 * s for s in CONTEINER_SEMI_CM)  # (1203, 234, 239)

# ---------------------------------------------------------------------------
# Variáveis de projeto
# ---------------------------------------------------------------------------
# PENDENTE #3: faixa por camada informada ao professor (23–67 cm), sem confirmação.
ESPESSURA_MIN_CM = 23.0
ESPESSURA_MAX_CM = 67.0

# ---------------------------------------------------------------------------
# Materiais: PNNL-15870 Rev.2 (DETWILER et al., 2021), frações em MASSA do bloco
# "Elemental", transcritas e conferidas contra o PDF em 07/11/2026:
#   108. Concrete, Portland (p. 92); 327. Steel, Low Carbon (1008) (p. 223);
#   274. Polyethylene, Borated (p. 190).
# PENDENTE #4: o professor ainda não confirmou composições/teor de boro.
# ---------------------------------------------------------------------------
DENSIDADES_G_CM3 = {"c": 2.3, "a": 7.872, "p": 1.0}

COMPOSICOES_WO = {
    "c": {  # Concrete, Portland — soma 1.000000
        "H": 0.010000, "C": 0.001000, "O": 0.529107, "Na": 0.016000,
        "Mg": 0.002000, "Al": 0.033872, "Si": 0.337021, "K": 0.013000,
        "Ca": 0.044000, "Fe": 0.014000,
    },
    "a": {  # Steel, Low Carbon (1008) — soma 1.000000
        "C": 0.001000, "Mn": 0.005000, "P": 0.000400, "S": 0.000500,
        "Fe": 0.993100,
    },
    "p": {  # Polyethylene, Borated (10 wt% B como B4C em C2H4) — soma 1.000000
        "H": 0.125355, "B": 0.100000, "C": 0.774645,
    },
}

# Densidade atômica total publicada pelo PNNL (átomos/b-cm), usada como
# verificação automática da transcrição no ambiente OpenMC.
DENSIDADE_ATOMICA_PNNL = {"c": 8.143e-02, "a": 8.526e-02, "p": 1.193e-01}

NOMES_MATERIAIS = {"c": "Concreto Portland", "a": "Aco 1008", "p": "Polietileno borado"}

# Tabela S(alfa,beta) para H no polietileno. Existe na ENDF/B-VII.1 do Yuri
# (c_H_in_CH2, conferido no cross_sections.xml em 07/11/2026). Decisão de
# modelagem a declarar no artigo; o concreto fica com gás livre.
USAR_SAB_POLIETILENO = True

# ---------------------------------------------------------------------------
# Detectores (esferas de ar, r = 22,9 cm, como no script do professor)
# ---------------------------------------------------------------------------
# PENDENTE #2: 1 m além do maior envelope admitido. O documento fixa y = 417 e
# x = 901,5, que correspondem a envelope de 200 cm (117 + 200 + 100 e
# 601,5 + 200 + 100). Com 3 x 67 = 201 cm, a folga até o centro é 99 cm, e a
# superfície da esfera fica a 76 cm da blindagem: sem sobreposição.
RAIO_DETECTOR_CM = 22.9
Z_DETECTOR_CM = -119.5 + 100.0  # "z_abdomen" do professor = -19,5 cm
DETECTOR_RADIAL_CM = (195.0, 417.0, Z_DETECTOR_CM)
DETECTOR_AXIAL_CM = (901.5, 0.0, Z_DETECTOR_CM)

# ---------------------------------------------------------------------------
# Fonte e normalização
# ---------------------------------------------------------------------------
POTENCIA_W = 22.0e6           # 22 MWt (script do professor)
Q_J_POR_FISSAO = 3.2e-11      # 200 MeV por fissão (script do professor)
# PENDENTE #6: P/Q ou nu*P/(Q*k). O código grava as grandezas por partícula da
# fonte e os tallies de fissão, nu-fissão e aquecimento, e calcula as três
# normalizações no pós-processamento, sem precisar rodar de novo.

# ---------------------------------------------------------------------------
# Dose
# ---------------------------------------------------------------------------
# PENDENTE #5: ICRP-116 (dose efetiva) ou H*(10) (ICRP-74). O OpenMC 0.15.3 só
# traz coeficientes de dose EFETIVA (data_source 'icrp116' ou 'icrp74');
# H*(10) não vem embutido. Por isso o modelo também grava o espectro nos
# detectores, para aplicar H*(10) depois, se for a escolha.
DOSE_DATA_SOURCE = "icrp116"
DOSE_GEOMETRIA = "AP"
META_DOSE_MSV_H = 0.1         # 10 mrem/h, meta de referência (ANL); não é limite regulatório

# ---------------------------------------------------------------------------
# Estatística do Monte Carlo
# ---------------------------------------------------------------------------
RSD_ALVO_DESENV = 0.05
RSD_ALVO_CONFIRMACAO = 0.02

# ---------------------------------------------------------------------------
# Base de dados (decisão fixa do professor)
# ---------------------------------------------------------------------------
N_DESENV = 200
N_TESTE = 80
N_CONFIRMACAO = 20            # escolhidas DEPOIS da otimização; não entram no DOE

# ---------------------------------------------------------------------------
# Otimização e confirmação (decisão de 11/11/2026, resposta ao Avaliador 2)
# ---------------------------------------------------------------------------
# A restrição usa o limite superior unilateral de 95% da previsão do GP,
# mu + 1,645 sigma em log10 D, porque a meta é um teto. Fixado antes da campanha.
K_SIGMA_RESTRICAO = 1.645
# As 20 confirmações são repartidas entre as fronteiras das três representações
# (física e controle, que formam o veredito, recebem um ponto a mais).
CONFIRMACOES_POR_REPR = {"fisica": 7, "controle": 7, "bruta": 6}
TAMANHOS_TREINO = (25, 50, 100)
N_SEQUENCIAS = 10
SEMENTE_DOE = 20261107
