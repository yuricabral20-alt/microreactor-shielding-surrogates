#!/bin/bash
# D4 (plano congelado, secao 3.1): abertura UNICA do teste reservado. Autorizada pelo Yuri em 28/11/2026 07:07 (Brasilia).
set -u
cd "$(dirname "$0")/../.."
PY=/home/claude/venv310/bin/python
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] inicio | $($PY --version 2>&1) | $($PY -c 'import numpy,scipy,pandas,sklearn,catboost,pymoo;print(numpy.__version__,scipy.__version__,pandas.__version__,sklearn.__version__,catboost.__version__,pymoo.__version__)')"
$PY aprender.py experimento --resultados ../03_OpenMC/trabalho/rev00/campanha/hstar10_refinado_poster_2026-11-15.csv \
  --normalizacao Hstar --avaliacao teste --saida analise_artigo/teste_reservado --rotulo _congelado
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] FIM (codigo $?)"
